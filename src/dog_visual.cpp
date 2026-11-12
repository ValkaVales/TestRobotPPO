// Robot dog PPO with 3D graphics, on ZygoGL.
//
// Two things are on screen at once that are hard to see any other way: what the robot is actually
// doing on the terrain, and which term of the shaped reward is currently winning. Almost every
// "the policy learned something stupid" turns out to be one reward term quietly dominating, and a
// number in a log does not show that as fast as a bar that is three times longer than the others.
//
// Modes
//   TRAIN  - PPO is running on N robots at once, one thread each (ParallelPpoTrainer). The robot you
//            see is one of them - N cycles through - and it wobbles on purpose (the policy is sampling).
//            Every simulation tick advances ALL robots by one step.
//   WATCH  - a SEPARATE environment, driven by the deterministic policy, or by the bare gait when
//            the residual is switched off. This is the honest comparison, and it is what would
//            run on hardware.
//
// Keys
//   Space        pause / resume            (standard sim keys)
//   S            single step               (standard sim keys)
//   Esc          exit
//   + / -        simulation steps per frame
//   E            TRAIN <-> WATCH
//   B            in WATCH: residual on/off - the learned policy against the bare gait
//   G            next gait
//   D / Shift+D  difficulty down / up - on the four slope terrains this IS the incline angle
//   R            restart the episode (in TRAIN: of the robot on screen)
//   N            in TRAIN: show the next robot
//   F            fast-forward 5 PPO updates with no drawing
//   V / L        save / load the policy (dog_policy.bin)
//   C            follow camera on/off
//   W            terrain wireframe on/off

#include <zygogl/zygogl.h>
#include <zygogl/debug/phys_drawer.h>
#include <zygogl/draw/terrain.h>

#include <zygo/app/sim_clock.h>
#include <zygo/ai/rl/parallel_ppo.h>
#include <robots/rl/robot_dog_env.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

using namespace zygo;
using namespace zygo::rl;
using namespace dogrl;


namespace
{
  const int WINDOW_W = 1440;
  const int WINDOW_H = 820;

  // Radius, in metres, of the terrain patch drawn around the robot.
  // The full 24 x 24 m field is 601 x 601 nodes = 720 000 triangles through immediate mode;
  // 4 m around the robot is about 2% of that and looks identical from a follow camera.
  const Real TERRAIN_DRAW_RADIUS_M = (Real)4.0;

  const uint COL_TEXT     = 0xd8dee9;
  const uint COL_DIM      = 0xd0daf6;
  const uint COL_ACCENT   = 0xe5c07b;
  const uint COL_GOOD     = 0x7bd88f;
  const uint COL_BAD      = 0xe06c75;
  const uint COL_PANEL    = 0x39414d;
  const uint COL_GROUND   = 0x4a5a3f;
  const uint COL_WIRE     = 0x30402c;
  const uint COL_CONTACT  = 0xffcc44;

  SimClock g_clock( 0.02, 1 );

  // Samples each robot contributes to one PPO update, and how many minibatches one epoch is cut into.
  // With 8 robots this is exactly the old single-robot setup: 4096 samples, minibatch 256.
  // More robots = a bigger, more varied rollout (every robot is on its own terrain) and proportionally bigger minibatches.
  const int STEPS_PER_ROBOT        = 512;
  const int MINIBATCHES_PER_EPOCH  = 16;

  // Declaration order matters: the trainer is destroyed first, and joins its threads before the environments go away.
  std::vector<std::unique_ptr<RobotDogEnv>> g_train_envs;
  std::unique_ptr<RobotDogEnv>        g_watch_env;
  std::unique_ptr<nn::ActorCriticNet> g_net;
  std::unique_ptr<ParallelPpoTrainer>       g_trainer;

  int g_robots   = 1;   // set in main(): hardware threads - 1, or the third command-line argument
  int g_view_env = 0;   // which training robot is on screen

  gl::PhysDrawer g_phys_draw;

  bool g_watch_mode   = false;
  bool g_residual_on  = true;
  bool g_follow_cam   = true;
  bool g_wireframe    = false;

  std::vector<Real> g_watch_obs;
  std::vector<Real> g_watch_action;

  DogGaitType       g_gait        = DogGaitType::WALK1;
  phys::SolverType  g_solver_type = phys::SolverType::REDUCED_COORDINATES; // ~4x cheaper per step than SI 2 x 50, at better quality
  phys::TerrainType g_terrain     = phys::TerrainType::MIXED;

  int  g_substeps = 2;
  int  g_velocity_iterations = 10;
  Real g_difficulty  = (Real)0.4;
  bool g_lighting    = true;

  // Direction the light travels. High, and off to one side, so slopes facing the light and slopes
  // facing away from it read differently - which is the whole point of having it.
  const Vector3 LIGHT_DIR( 0.45, 0.35, -0.82 );

  // The whole training history of the return, squeezed into a fixed number of columns - nothing ever scrolls out.
  //
  // Every training episode first goes through a moving average of the last SMOOTH_EPISODES episodes (all robots together), so even
  // the first minutes are a readable line, not the raw spikes of the curve next to it. The smoothed values are kept in BUCKETS
  // equal buckets: when they run out, neighbours merge in pairs and every bucket covers twice as many episodes.
  // Memory and drawing cost stay constant however long the training runs.
  class ReturnHistory
  {
  public:
    enum { BUCKETS = 256, SMOOTH_EPISODES = 100 };

  private:
    double sum  [BUCKETS];
    int    count[BUCKETS];
    int    used       = 0;
    int    per_bucket = 1;

    Real   window[SMOOTH_EPISODES];
    int    window_fill = 0;
    int    window_pos  = 0;
    double window_sum  = 0.0;

    long long episodes      = 0;
    Real      last_smoothed = REAL_ZERO;

  public:
    void clear()
    {
      used = 0;
      per_bucket = 1;
      window_fill = window_pos = 0;
      window_sum = 0.0;
      episodes = 0;
      last_smoothed = REAL_ZERO;
    }

    void add( Real episode_return )
    {
      if ( window_fill < SMOOTH_EPISODES )
        ++window_fill;
      else
        window_sum -= window[window_pos];

      window[window_pos] = episode_return;
      window_sum += episode_return;
      window_pos = ( window_pos + 1 ) % SMOOTH_EPISODES;

      last_smoothed = (Real)( window_sum / window_fill );

      if ( used == 0 || count[used - 1] >= per_bucket )
      {
        if ( used == BUCKETS )
        {
          // all buckets are full and equal: merge neighbours, the last one comes out full as well
          for ( int i = 0; i < BUCKETS / 2; ++i )
          {
            sum  [i] = sum  [2 * i] + sum  [2 * i + 1];
            count[i] = count[2 * i] + count[2 * i + 1];
          }

          used = BUCKETS / 2;
          per_bucket *= 2;
        }

        sum  [used] = 0.0;
        count[used] = 0;
        ++used;
      }

      sum  [used - 1] += last_smoothed;
      count[used - 1] += 1;

      ++episodes;
    }

    int       size()                const { return used; }
    Real      valueAt( int i )      const { return (Real)( sum[i] / count[i] ); }
    long long episodesCount()       const { return episodes; }
    int       episodesPerBucket()   const { return per_bucket; }
    Real      current()             const { return last_smoothed; }
  };

  ReturnHistory g_history; // TRAIN episodes only: WATCH episodes are a different (deterministic) policy

  std::vector<Real> g_return_curve; // total return of every finished episode - of ALL robots in TRAIN
  Real g_cur_return = REAL_ZERO;    // WATCH only; in TRAIN the trainer keeps it per robot

  char g_message[160] = "";
  int  g_message_until_ms = 0;

  char const* const POLICY_FILE = "dog_policy.bin";
}


static void setMessage( char const* text )
{
  snprintf( g_message, sizeof( g_message ), "%s", text );
  g_message_until_ms = gl::timeMs() + 2500;
}

static RobotDogEnv& activeEnv()
{
  return g_watch_mode ? *g_watch_env : *g_train_envs[(size_t)g_view_env];
}

static void forAllEnvs( void (*fn)( RobotDogEnv& ) )
{
  for ( auto& e : g_train_envs )
    fn( *e );

  fn( *g_watch_env );
}

static void addToReturnCurve( Real value )
{
  g_return_curve.push_back( value );

  if ( g_return_curve.size() > 400 )
    g_return_curve.erase( g_return_curve.begin() );
}

static void addTrainingEpisode( Real value )
{
  addToReturnCurve( value );
  g_history.add( value );
}

// Restarts the episode of whichever environment is on screen, so a change to the terrain or the
// difficulty is visible NOW instead of whenever the current episode happens to end. With 60-second
// episodes that wait is about 40 seconds of wall clock, which reads as "nothing happened".
//
// In TRAIN a change of the terrain or the difficulty restarts EVERY robot (all_robots = true) - otherwise the
// rollout would keep mixing the old terrain into the new one for up to a minute.
static void restartActiveEpisode( bool all_robots )
{
  if ( g_watch_mode )
    g_watch_env->reset( g_watch_obs.data() );
  else
  if ( all_robots )
    g_trainer->resetAllEpisodes();         // goes through the trainer: it caches the observations
  else
    g_trainer->resetEpisode( g_view_env );

  g_cur_return = REAL_ZERO;
}


// ------------------------------------------------------------------------------------ setup
static RobotDogEnvConfig makeEnvConfig()
{
  RobotDogEnvConfig cfg;
  // Two different "steps":
  //   physics_dt                 - one PHYSICS step: 5 ms, 200 of them per simulated second;
  //   physics_steps_per_control  - how many physics steps one POLICY decision spans. 4 -> the policy acts every 20 ms, 50 times per second.
  //
  // Everything PPO counts is in decisions: gamma = 0.99 looks about 1 / (1 - gamma) = 100 decisions ahead - 2 s at 50 Hz, but only 0.5 s
  // at one decision per physics step, too short to see a fall coming. Measured on MIXED 0.4, deterministic policy, 12 episodes:
  //   bare gait               12 of 12 fell, 23 s on average
  //   1 step,  3.4 robot-h    12 of 12 fell, 25 s
  //   4 steps, 5.2 robot-h     9 of 12 fell, 36 s
  //
  // Side effects of 4: an episode is 3000 decisions instead of 12000, and the return of a full episode is ~4x smaller.
  cfg.physics_dt                  = (Real)0.005;
  cfg.physics_steps_per_control   = 4;

  cfg.solver_type                 = g_solver_type;
  cfg.solver_substeps             = g_substeps;
  cfg.solver_velocity_iterations  = g_velocity_iterations;

  cfg.difficulty    = g_difficulty;
  cfg.terrain_type  = g_terrain;
  cfg.gait          = g_gait;
  cfg.command.vx    = (Real)0.12;

  return cfg;
}

static void buildAll()
{
  // Tear down in dependency order: the trainer's threads hold pointers into the environments.
  g_trainer.reset();
  g_net.reset();
  g_train_envs.clear();

  std::vector<IEnvironment*> env_ptrs;

  for ( int i = 0; i < g_robots; ++i )
  {
    g_train_envs.emplace_back( new RobotDogEnv( makeEnvConfig() ) );
    env_ptrs.push_back( g_train_envs.back().get() );
  }

  g_watch_env.reset( new RobotDogEnv( makeEnvConfig() ) );

  if ( g_view_env >= g_robots )
    g_view_env = 0;

  nn::ActorCriticConfig ac;
  ac.obs_size               = OBS_SIZE;
  ac.action_outputs         = ACTION_SIZE;
  ac.trunk_hidden           = { 128, 128 };
  ac.hidden_activation      = nn::Activation::ELU;
  ac.actor_output_scale     = (Real)0.01;
  ac.normalize_observations = true;

  g_net.reset( new nn::ActorCriticNet( ac ) );
  g_net->enablePolicyLogStd( (Real)-1.6 );

  PpoConfig ppo;
  ppo.rollout_steps       = STEPS_PER_ROBOT * g_robots; // the TOTAL, split between the robots
  ppo.epochs              = 5;
  ppo.minibatch_size      = std::max( 64, ppo.rollout_steps / MINIBATCHES_PER_EPOCH );
  ppo.learning_rate       = (Real)1e-4; // only the starting value: the rate adapts after every update (desired_kl)
  ppo.desired_kl          = (Real)0.01;
  ppo.target_kl           = (Real)0.03; // the early stop stays as a safety net, above desired_kl
  ppo.entropy_coeff       = REAL_ZERO;
  ppo.normalize_advantage = true;

  g_trainer.reset( new ParallelPpoTrainer( env_ptrs, *g_net, ppo, PolicyKind::CONTINUOUS ) );
  g_trainer->setMaxStepsInEpisode( g_train_envs[0]->maxStepsInEpisode() );

  g_watch_obs   .assign( OBS_SIZE, REAL_ZERO );
  g_watch_action.assign( ACTION_SIZE, REAL_ZERO );

  g_watch_env->reset( g_watch_obs.data() );

  g_return_curve.clear();
  g_history.clear(); // a fresh network - a fresh history
  g_cur_return = REAL_ZERO;
}


// ------------------------------------------------------------------------------------ stepping
// TRAIN: all robots advance `steps` steps in parallel - one call per frame, not one per step, so the threads
// wake up once per frame instead of once per step. When the rollout fills in the middle, the PPO update runs
// inside advance() and the rest of the frame's steps are simply not taken.
static void trainSteps( int steps )
{
  g_trainer->advance( steps );

  std::vector<Real> finished;
  g_trainer->takeFinishedEpisodes( finished );

  for ( Real r : finished )
    addTrainingEpisode( r );
  }

static void watchStep()
{
  // WATCH: a separate environment, deterministic policy (or none at all).
  g_watch_env->setResidualEnabled( g_residual_on );

  if ( g_residual_on )
    g_trainer->actDeterministic( g_watch_obs.data(), g_watch_action.data() );
  else
  {
    for ( int i = 0; i < ACTION_SIZE; ++i )
      g_watch_action[i] = REAL_ZERO;
  }

  StepResult sr = g_watch_env->step( g_watch_action.data(), g_watch_obs.data() );

  g_cur_return += sr.reward;

  if ( sr.isDone() )
  {
    if ( sr.terminated && g_watch_env->info().termination_reason )
      setMessage( g_watch_env->info().termination_reason );

    addToReturnCurve( g_cur_return );
    g_cur_return = REAL_ZERO;

    g_watch_env->reset( g_watch_obs.data() );
  }
}


// ------------------------------------------------------------------------------------ 3D drawing
static void drawTerrainAroundRobot( RobotDogEnv& env )
{
  phys::HeightField const& hf = env.heightField();
  Vector3 const& p = env.robot().trunk().centerOfMassPos();

  const Real cell = (Real)hf.cellSize();
  const int half  = (int)( TERRAIN_DRAW_RADIUS_M / cell );

  // Node index of the cell under the robot.
  const int ix = (int)( ( p.x - (Real)hf.originX() ) / cell );
  const int iy = (int)( ( p.y - (Real)hf.originY() ) / cell );

  gl::drawHeightFieldPatchXY(
      (Real)hf.originX(), (Real)hf.originY(), cell, hf.sizeX(), hf.sizeY(), hf.nodeHeights().data()
    , ix - half, iy - half, 2 * half, 2 * half
    , COL_GROUND );

  if ( g_wireframe )
  {
    gl::drawHeightFieldPatchWireXY(
        (Real)hf.originX(), (Real)hf.originY(), cell, hf.sizeX(), hf.sizeY(), hf.nodeHeights().data()
      , ix - half, iy - half, 2 * half, 2 * half
      , COL_WIRE, (Real)0.002 );
  }
}

static void drawFootMarkers( RobotDogEnv& env )
{
  const DogLegId legs[4] =
  {
      DogLegId::FrontLeft
    , DogLegId::FrontRight
    , DogLegId::RearLeft
    , DogLegId::RearRight
  };

  for ( int i = 0; i < 4; ++i )
  {
    Vector3 foot;

    if ( !env.robot().footWorldPos( legs[i], foot ) )
      continue;

    gl::drawSphere( foot, 0.022, COL_CONTACT, 8 );
  }
}

static void drawCommandArrow( RobotDogEnv& env )
{
  phys::RigidBody const& trunk = env.robot().trunk();

  Vector3 const from = trunk.centerOfMassPos();
  Vector3 const dir  = trunk.localDirToWorld( Vector3( 1, 0, 0 ) );

  gl::drawArrow3( from, from + dir * (Real)0.35, COL_ACCENT, (Real)0.04 );
}

static void draw3D()
{
  RobotDogEnv& env = activeEnv();

  if ( g_follow_cam )
    gl::camera().setViewPoint( env.robot().trunk().centerOfMassPos() );

  gl::camera().updateCameraPos();

  // The light must be aimed AFTER the camera matrix is set, otherwise GL stores it in eye space
  // and it turns with the camera - every slope then gets the same shade and the terrain looks
  // flat no matter how bumpy it is.
  if ( g_lighting )
    gl::setLightDirection( LIGHT_DIR );

  drawTerrainAroundRobot( env );

  env.robot().draw( g_phys_draw, 0.0 );
  env.physicsWorld().draw( g_phys_draw );

  drawFootMarkers( env );
  drawCommandArrow( env );
}


// ------------------------------------------------------------------------------------ HUD
static void drawRewardBars()
{
  RewardTerms const& t = activeEnv().info().reward;

  struct Row { char const* name; Real value; };

  Row rows[] =
  {
      { "velocity"      , t.velocity         }
    , { "lateral"       , t.lateral          }
    , { "yaw"           , t.yaw              }
    , { "orientation"   , t.orientation      }
    , { "height"        , t.height           }
    , { "torque"        , t.torque           }
    , { "joint vel"     , t.joint_velocity   }
    , { "action rate"   , t.action_rate      }
    , { "action mag"    , t.action_magnitude }
    , { "alive"         , t.alive            }
    , { "termination"   , t.termination      }
  };

  const int n = (int)( sizeof( rows ) / sizeof( rows[0] ) );

  const Real x0   = (Real)WINDOW_W - (Real)330;
  const Real y0   = (Real)165;
  const Real line = (Real)18;
  const Real mid  = x0 + (Real)150;
  const Real span = (Real)120;

  // Scale to the largest term present, so a term two orders of magnitude smaller is still visible
  // as "nearly nothing" rather than as an invisible zero.
  Real scale = (Real)0.1;
  for ( int i = 0; i < n; ++i )
    scale = std::fmax( scale, std::fabs( rows[i].value ) );

  gl::setColor( COL_DIM );
  gl::printHUD( x0, y0 - 12, "reward terms (per control step)", gl::Font::Helvetica12 );

  for ( int i = 0; i < n; ++i )
  {
    const Real y = y0 + (Real)i * line;

    gl::setColor( COL_DIM );
    gl::printHUD( x0, y + 4, rows[i].name, gl::Font::Helvetica12 );

    const Real len = rows[i].value / scale * span;

    gl::fillRectHUD( mid, y - 5, mid + len, y + 2, ( rows[i].value >= REAL_ZERO ) ? COL_GOOD : COL_BAD );
    gl::drawLineHUD( mid, y - 8, mid, y + 5, COL_PANEL );

    char buf[32];
    snprintf( buf, sizeof( buf ), "%+.3f", (double)rows[i].value );
    gl::setColor( COL_DIM );
    gl::printHUD( mid + span + 10, y + 4, buf, gl::Font::Helvetica12 );
  }

  char buf[64];
  snprintf( buf, sizeof( buf ), "total  %+.3f", (double)t.total );
  gl::setColor( COL_TEXT );
  gl::printHUD( x0, y0 + (Real)n * line + 8, buf );
}

static void drawReturnHistory()
{
  const Real x0 = (Real)16 + (Real)360 + (Real)20; // right of the last-400 curve
  const Real y0 = (Real)WINDOW_H - (Real)150;
  const Real w  = (Real)520;
  const Real h  = (Real)120;

  gl::fillRectHUD( x0, y0, x0 + w, y0 + h, 0x20252c );
  gl::drawRectHUD( x0, y0, x0 + w, y0 + h, COL_PANEL );

  char buf[160];

  gl::setColor( COL_DIM );
  snprintf( buf, sizeof( buf ), "whole training: mean of the last %d episodes   |   %lld episodes, %d per column",
            (int)ReturnHistory::SMOOTH_EPISODES, g_history.episodesCount(), g_history.episodesPerBucket() );
  gl::printHUD( x0 + 6, y0 - 6, buf, gl::Font::Helvetica12 );

  const int n = g_history.size();

  if ( n < 2 )
    return;

  Real lo = g_history.valueAt( 0 );
  Real hi = lo;

  for ( int i = 1; i < n; ++i )
  {
    lo = std::fmin( lo, g_history.valueAt( i ) );
    hi = std::fmax( hi, g_history.valueAt( i ) );
  }

  if ( hi - lo < (Real)1e-6 )
    hi = lo + REAL_ONE;

  snprintf( buf, sizeof( buf ), "%.0f", (double)hi );
  gl::printHUD( x0 + w - 44, y0 + 12, buf, gl::Font::Helvetica12 );
  snprintf( buf, sizeof( buf ), "%.0f", (double)lo );
  gl::printHUD( x0 + w - 44, y0 + h - 4, buf, gl::Font::Helvetica12 );

  snprintf( buf, sizeof( buf ), "now %.0f", (double)g_history.current() );
  gl::setColor( COL_ACCENT );
  gl::printHUD( x0 + 6, y0 + 14, buf, gl::Font::Helvetica12 );

  // the whole history always spans the full width
  const Real dx = w / (Real)( n - 1 );

  gl::HUDLineStrip strip( COL_ACCENT );

  for ( int i = 0; i < n; ++i )
  {
    const Real v = ( g_history.valueAt( i ) - lo ) / ( hi - lo );
    strip.add( x0 + (Real)i * dx, y0 + h - v * h );
  }
}

static void drawReturnCurve()
{
  const Real x0 = (Real)16;
  const Real y0 = (Real)WINDOW_H - (Real)150;
  const Real w  = (Real)360;
  const Real h  = (Real)120;

  gl::fillRectHUD( x0, y0, x0 + w, y0 + h, 0x20252c );
  gl::drawRectHUD( x0, y0, x0 + w, y0 + h, COL_PANEL );

  gl::setColor( COL_DIM );
  gl::printHUD( x0 + 6, y0 - 6, "episode return (last 400)", gl::Font::Helvetica12 );

  if ( g_return_curve.size() < 2 )
    return;

  Real lo = g_return_curve[0];
  Real hi = g_return_curve[0];

  for ( size_t i = 1; i < g_return_curve.size(); ++i )
  {
    lo = std::fmin( lo, g_return_curve[i] );
    hi = std::fmax( hi, g_return_curve[i] );
  }

  if ( hi - lo < (Real)1e-6 )
    hi = lo + REAL_ONE;

  char buf[32];
  snprintf( buf, sizeof( buf ), "%.0f", (double)hi );
  gl::printHUD( x0 + w - 44, y0 - 4, buf, gl::Font::Helvetica12 );
  snprintf( buf, sizeof( buf ), "%.0f", (double)lo );
  gl::printHUD( x0 + w - 44, y0 + h - 4, buf, gl::Font::Helvetica12 );

  const int   n  = (int)g_return_curve.size();
  const Real  dx = w / (Real)399;

  gl::HUDLineStrip strip( COL_GOOD );

  for ( int i = 0; i < n; ++i )
  {
    const Real v = ( g_return_curve[(size_t)i] - lo ) / ( hi - lo );
    strip.add( x0 + (Real)i * dx, y0 + h - v * h );
  }
}

static char const* solverTypeName( phys::SolverType solver_type )
{
  switch ( solver_type )
  {
  case phys::SolverType::SEQUENTIAL_IMPULSES: return "SEQUENTIAL_IMPULSES";
  case phys::SolverType::REDUCED_COORDINATES: return "REDUCED_COORDINATES";
  default: return "UNKNOWN";
  }
}

static void drawHud()
{
  gl::ScopedHUD screen;

  RobotDogEnv& env = activeEnv();
  RobotDogEnvInfo const& info = env.info();
  PpoStats const& st = g_trainer->lastStats();

  char buf[192];
  Real y = (Real)22;
  const Real line = (Real)19;
  const Real x = (Real)16;

  gl::setColor( g_watch_mode ? COL_ACCENT : COL_TEXT );

  char view_desc[48];
  if ( g_watch_mode )
    snprintf( view_desc, sizeof( view_desc ), "%s", g_residual_on ? "gait + policy" : "gait only" );
  else
    snprintf( view_desc, sizeof( view_desc ), "robot %d of %d on %d threads", g_view_env + 1, g_robots, g_robots );

  snprintf( buf, sizeof( buf ), "%s   |   %s   |   fps %d",
            g_watch_mode ? "WATCH (deterministic)" : "TRAIN (sampling)",
            view_desc,
            gl::fps() );
  gl::printHUD( x, y, buf, gl::Font::Helvetica18 );
  y += line + 6;

  gl::setColor( COL_ACCENT );

  // For the slope terrains the difficulty knob IS the incline, so show degrees: 0.45 means
  // nothing, 13.5 degrees is a number you can compare against what the real robot manages.
  char terrain_desc[64];

  if ( phys::isSlopeType( g_terrain ) )
    snprintf( terrain_desc, sizeof( terrain_desc ), "%s %.1f deg", phys::terrainTypeName( g_terrain ), (double)phys::slopeAngleDegrees( g_difficulty ) );
  else
    snprintf( terrain_desc, sizeof( terrain_desc ), "%s %.2f", phys::terrainTypeName( g_terrain ), (double)g_difficulty );

  snprintf( buf, sizeof( buf ), "solver %s  (%d substeps, %d iterations)  |  terrain %s  |  gait %s  |  %d steps/frame%s",
            solverTypeName( g_solver_type ),
            g_substeps,
            g_velocity_iterations,
            terrain_desc,
            GaitGenerator::gaitTypeName( g_gait ),
            g_clock.ticksPerFrame(), g_clock.isPaused() ? "   [PAUSED]" : "" );
  gl::printHUD( x, y, buf );
  y += line + 8;

  gl::setColor( COL_TEXT );

  snprintf( buf, sizeof( buf ), "env steps      %lld", g_trainer->totalEnvSteps() );
  gl::printHUD( x, y, buf ); y += line;

  snprintf( buf, sizeof( buf ), "ppo updates    %d", g_trainer->updatesDone() );
  gl::printHUD( x, y, buf ); y += line;

  snprintf( buf, sizeof( buf ), "rollout        %d / %d   (%d per robot)", g_trainer->rolloutFill(), g_trainer->rolloutCapacity(), g_trainer->stepsPerEnv() );
  gl::printHUD( x, y, buf ); y += line;

  snprintf( buf, sizeof( buf ), "episode        %d   step %d / %d",
            (int)env.episodeIndex(), env.stepInEpisode(), env.maxStepsInEpisode() );
  gl::printHUD( x, y, buf ); y += line + 8;

  snprintf( buf, sizeof( buf ), "forward vel    %+.3f m/s   (target %+.3f)",
            (double)info.forward_velocity, (double)env.cfg().command.vx );
  gl::printHUD( x, y, buf ); y += line;

  snprintf( buf, sizeof( buf ), "lateral / yaw  %+.3f m/s   %+.3f rad/s",
            (double)info.lateral_velocity, (double)info.yaw_rate );
  gl::printHUD( x, y, buf ); y += line;

  snprintf( buf, sizeof( buf ), "body height    %.3f m    tilt cos %.3f    clearance %.3f m    ground tilt %.0f deg    last fall: %s",
            (double)info.body_height, (double)info.tilt_cos, (double)info.trunk_clearance,
            std::acos( std::fmin( 1.0, std::fmax( -1.0, (double)info.ground_tilt_cos ) ) ) * 57.2958,
            env.lastTerminationReason() ? env.lastTerminationReason() : "-" );
  gl::printHUD( x, y, buf ); y += line;

  snprintf( buf, sizeof( buf ), "distance       %.2f m    contacts %d   torque^2 %.1f",
            (double)info.distance_travelled, info.contacts_count, (double)info.torque_sq_sum );
  gl::printHUD( x, y, buf ); y += line + 8;

  {
    SlopeAdaptationParams const& sa = env.robot().controller().gaitGenerator().slopeAdaptation();

    gl::setColor( sa.enabled ? COL_ACCENT : COL_DIM );
    snprintf( buf, sizeof( buf ), "slope %s: used (%+.1f, %+.1f) deg   true (%+.1f, %+.1f)   src %s   pts %d",
              sa.enabled ? "ON " : "off",
              (double)( env.slopePitchUsed() * 57.2958 ), (double)( env.slopeRollUsed() * 57.2958 ),
              (double)( env.slopePitchTrue() * 57.2958 ), (double)( env.slopeRollTrue() * 57.2958 ),
              slopeSourceName( env.slopeSource() ), env.terrainEstimator().pointsCount() );
    gl::printHUD( x, y, buf ); y += line;

    snprintf( buf, sizeof( buf ), "body parallel k = %.2f   com shift gain = %.2f   (h = %.2f m, shift now %.1f cm)",
              (double)sa.body_parallel_coeff_up, (double)sa.com_shift_gain, (double)sa.com_height_m,
              (double)( sa.com_shift_gain * sa.com_height_m * std::tan( env.slopePitchUsed() ) * 100 ) );
    gl::printHUD( x, y, buf ); y += line + 4;
  }

  // What the policy does with the stance width (action 12): the command, and the width each leg actually has -
  // a leg on the ground keeps the width it landed with, so the four numbers lag the command by up to one gait period.
  {
    GaitGenerator const& gg = env.robot().controller().gaitGenerator();

    gl::setColor( COL_TEXT );
    snprintf( buf, sizeof( buf ), "stance width  %+4.0f mm per side   (legs FL %+3.0f  FR %+3.0f  RL %+3.0f  RR %+3.0f)",
              (double)( gg.stanceWidthOffset() * 1000 ),
              (double)( gg.legStanceWidthOffset( DogLegId::FrontLeft  ) * 1000 ), (double)( gg.legStanceWidthOffset( DogLegId::FrontRight ) * 1000 ),
              (double)( gg.legStanceWidthOffset( DogLegId::RearLeft   ) * 1000 ), (double)( gg.legStanceWidthOffset( DogLegId::RearRight  ) * 1000 ) );
    gl::printHUD( x, y, buf ); y += line;
  }

  gl::setColor( COL_DIM );
  snprintf( buf, sizeof( buf ), "ent %6.2f   kl %7.4f   clip %4.2f   |grad| %6.3f   mean len %6.1f   lr %.1e",
            (double)st.entropy, (double)st.approx_kl, (double)st.clip_fraction,
            (double)st.grad_norm, (double)st.mean_episode_length,
            (double)( g_trainer->updatesDone() > 0 ? st.learning_rate : g_trainer->opt().learningRate() ) );
  gl::printHUD( x, y, buf ); y += line;

  // help
  gl::setColor( COL_DIM );
  Real hy = (Real)22;
  char const* help[] =
  {
      "Space pause    S step      + / - speed"
    , "E  train / watch           B  policy on/off"
    , "G  next gait               D / Shift+D  difficulty"
    , "R  restart episode         F  fast 500 updates"
    , "V / L  save / load         C  follow camera"
    , "T  next terrain           W  wireframe"
    , "1  lighting   N  next robot   Esc  exit"
    , "[ / ]  body parallel k     ; / '  com shift gain"
    , "0  slope adapt on/off      9  slope source"
  };

  const int help_lines = (int)( sizeof( help ) / sizeof( help[0] ) );

  for ( int i = 0; i < help_lines; ++i )
  {
    gl::printHUD( (Real)WINDOW_W - 330, hy, help[i], gl::Font::Helvetica12 );
    hy += 15;
  }

  drawRewardBars();
  drawReturnCurve();
  drawReturnHistory();

  if ( g_message[0] && gl::timeMs() < g_message_until_ms )
  {
    gl::setColor( COL_ACCENT );
    gl::printHUD( x, (Real)WINDOW_H - 20, g_message, gl::Font::Helvetica18 );
  }
}

static void draw()
{
  gl::clearFrame();

  draw3D();
  drawHud();

  gl::swapBuffers();
}

static void idle()
{
  int steps = 0;

  for ( int i = 0; i < g_clock.ticksPerFrame(); ++i )
  {
    if ( !g_clock.stepAllowed() )
      break;

    g_clock.beginStep();

    if ( g_watch_mode )
      watchStep();
    else
      ++steps;
  }

  if ( steps > 0 )
    trainSteps( steps );

  gl::postRedisplay();
}


// ------------------------------------------------------------------------------------ keys
namespace
{
  class FuncKey : public gl::KeyCallback
  {
  private:
    void (*fn)();

  public:
    explicit FuncKey( void (*fn)() ) : fn( fn ) {}
    virtual void onKey( uchar ) { fn(); }
  };

  void reportDifficulty()
  {
    char buf[80];

    if ( phys::isSlopeType( g_terrain ) )
      snprintf( buf, sizeof( buf ), "%s, %.1f degrees", phys::terrainTypeName( g_terrain ), (double)phys::slopeAngleDegrees( g_difficulty ) );
    else
      snprintf( buf, sizeof( buf ), "difficulty %.2f", (double)g_difficulty );

    setMessage( buf );
  }

  void reportSubstepsAndVelocityIterations()
  {
    char buf[80];
    snprintf( buf, sizeof( buf ), "%d substeps, %d velocity iterations", g_substeps, g_velocity_iterations );
    setMessage( buf );
  }

  void onFaster() { int n = g_clock.ticksPerFrame() * 2; if ( n > 1024 ) n = 1024; g_clock.setTicksPerFrame( n ); }
  void onSlower() { int n = g_clock.ticksPerFrame() / 2; if ( n <    1 ) n =    1; g_clock.setTicksPerFrame( n ); }

  void onToggleMode()
  {
    g_watch_mode = !g_watch_mode;

    if ( g_watch_mode )
      g_watch_env->reset( g_watch_obs.data() );

    g_cur_return = REAL_ZERO;

    setMessage( g_watch_mode ? "watching the deterministic policy (training paused)" : "training" );
  }

  void onToggleResidual()
  {
    g_residual_on = !g_residual_on;
    setMessage( g_residual_on ? "gait + learned residual" : "bare gait - the baseline" );
  }

  void onNextSolverType()
  {
    switch ( g_solver_type )
    {
    case phys::SolverType::SEQUENTIAL_IMPULSES: g_solver_type = phys::SolverType::REDUCED_COORDINATES; break;
    case phys::SolverType::REDUCED_COORDINATES: g_solver_type = phys::SolverType::SEQUENTIAL_IMPULSES; break;
    default:
      g_solver_type = phys::SolverType::SEQUENTIAL_IMPULSES;
    }

    buildAll();
    setMessage( solverTypeName( g_solver_type ) );
  }

  void onNextGait()
  {
    // CUSTOM is skipped: it has no preset, its params come from setParams*().
    static const DogGaitType CYCLE[] =
    {
        DogGaitType::CRAWL1, DogGaitType::CRAWL2, DogGaitType::CRAWL3, DogGaitType::CRAWL4
      , DogGaitType::WALK1 , DogGaitType::WALK2 , DogGaitType::WALK3 , DogGaitType::WALK4
      , DogGaitType::TROT  , DogGaitType::GALLOP
    };

    const int n = (int)( sizeof( CYCLE ) / sizeof( CYCLE[0] ) );

    int idx = 0;
    for ( int i = 0; i < n; ++i )
    {
      if ( CYCLE[i] == g_gait )
      {
        idx = i;
        break;
      }
    }

    g_gait = CYCLE[( idx + 1 ) % n];

    buildAll();

    char buf[64];
    snprintf( buf, sizeof( buf ), "gait %d of %d - everything rebuilt", ( idx + 1 ) % n + 1, n );
    setMessage( buf );
  }

  void onHarder()
  {
    g_difficulty += (Real)0.05;
    if ( g_difficulty > REAL_ONE ) g_difficulty = REAL_ONE;

    forAllEnvs( []( RobotDogEnv& e ) { e.setDifficulty( g_difficulty ); } );

    restartActiveEpisode( true );
    reportDifficulty();
  }
  void onEasier()
  {
    g_difficulty -= (Real)0.05;
    if ( g_difficulty < REAL_ZERO ) g_difficulty = REAL_ZERO;

    forAllEnvs( []( RobotDogEnv& e ) { e.setDifficulty( g_difficulty ); } );

    restartActiveEpisode( true );
    reportDifficulty();
  }

  void onIncSubsteps()
  {
    if ( ++g_substeps > 5 )
      g_substeps = 5;
    buildAll();
    reportSubstepsAndVelocityIterations();
  }
  void onDecSubsteps()
  {
    if ( --g_substeps < 1 )
      g_substeps = 1;
    buildAll();
    reportSubstepsAndVelocityIterations();
  }

  void onIncVelocityIterations()
  {
    if ( g_velocity_iterations >= 100 )
    {
      g_velocity_iterations += 10;
      if ( g_velocity_iterations > 200 )
        g_velocity_iterations = 200;
    } else
    if ( g_velocity_iterations >= 20 )
    {
      g_velocity_iterations += 5;
    } else
    if ( g_velocity_iterations >= 10 )
    {
      g_velocity_iterations += 2;
    } else
    {
      g_velocity_iterations++;
    }

    buildAll();
    reportSubstepsAndVelocityIterations();
  }
  void onDecVelocityIterations()
  {
    if ( g_velocity_iterations >= 110 )
    {
      g_velocity_iterations -= 10;
    } else
    if ( g_velocity_iterations >= 25 )
    {
      g_velocity_iterations -= 5;
    } else
    if ( g_velocity_iterations >= 12 )
    {
      g_velocity_iterations -= 2;
    } else
    {
      if ( --g_velocity_iterations < 1 )
        g_velocity_iterations = 1;
    }

    buildAll();
    reportSubstepsAndVelocityIterations();
  }

  void onRestart()
  {
    restartActiveEpisode( false );
    setMessage( "episode restarted" );
  }

  void onNextRobot()
  {
    g_view_env = ( g_view_env + 1 ) % g_robots;

    char buf[48];
    snprintf( buf, sizeof( buf ), "robot %d of %d", g_view_env + 1, g_robots );
    setMessage( buf );
  }

  void onFastForward()
  {
    std::vector<Real> finished;

    for ( int i = 0; i < 500; ++i )
    {
      g_trainer->runIteration();

      g_trainer->takeFinishedEpisodes( finished );
      for ( Real r : finished )
        addTrainingEpisode( r );
      finished.clear();
    }

    setMessage( "fast-forwarded 500 PPO updates" );
  }

  void onSave() { setMessage( g_net->saveToFile( POLICY_FILE ) ? "policy saved" : "SAVE FAILED" ); }
  void onLoad() { setMessage( g_net->loadFromFile( POLICY_FILE ) ? "policy loaded" : "LOAD FAILED (wrong shape?)" ); }

  void onToggleCam()  { g_follow_cam = !g_follow_cam; setMessage( g_follow_cam ? "follow camera on" : "follow camera off - mouse is free" ); }
  void onToggleWire() { g_wireframe = !g_wireframe; }

  void onToggleLight()
  {
    g_lighting = !g_lighting;

    if ( g_lighting )
      gl::enableLighting();
    else
      gl::disableLighting();

    setMessage( g_lighting ? "lighting on" : "lighting off (flat shading)" );
  }

  void applySlopeParams( void (*edit)( SlopeAdaptationParams& ) )
  {
    // All environments must agree, or TRAIN and WATCH would be different robots.
    for ( auto& e : g_train_envs )
      edit( e->robot().controller().gaitGenerator().slopeAdaptation() );

    edit( g_watch_env->robot().controller().gaitGenerator().slopeAdaptation() );

    SlopeAdaptationParams const& sa = g_watch_env->robot().controller().gaitGenerator().slopeAdaptation();
    char buf[96];
    snprintf( buf, sizeof( buf ), "slope adaptation %s: parallel k %.2f, shift gain %.2f",
              sa.enabled ? "on" : "off", (double)sa.body_parallel_coeff_up, (double)sa.com_shift_gain );
    setMessage( buf );
  }

  void onParallelUp()   { applySlopeParams( []( SlopeAdaptationParams& p ){ p.body_parallel_coeff_up = p.body_parallel_coeff_down = std::fmin( (Real)1.2, p.body_parallel_coeff_up + (Real)0.1 ); } ); }
  void onParallelDown() { applySlopeParams( []( SlopeAdaptationParams& p ){ p.body_parallel_coeff_up = p.body_parallel_coeff_down = std::fmax( REAL_ZERO,  p.body_parallel_coeff_up - (Real)0.1 ); } ); }
  void onShiftUp()      { applySlopeParams( []( SlopeAdaptationParams& p ){ p.com_shift_gain = std::fmin( (Real)1.5, p.com_shift_gain + (Real)0.1 ); } ); }
  void onShiftDown()    { applySlopeParams( []( SlopeAdaptationParams& p ){ p.com_shift_gain = std::fmax( REAL_ZERO,  p.com_shift_gain - (Real)0.1 ); } ); }
  void onToggleSlope()  { applySlopeParams( []( SlopeAdaptationParams& p ){ p.enabled = !p.enabled; } ); }

  void onToggleSlopeSource()
  {
    SlopeSource next = ( g_watch_env->slopeSource() == SlopeSource::ESTIMATED ) ? SlopeSource::GROUND_TRUTH : SlopeSource::ESTIMATED;

    for ( auto& e : g_train_envs )
      e->setSlopeSource( next );

    g_watch_env->setSlopeSource( next );

    char buf[64];
    snprintf( buf, sizeof( buf ), "slope source: %s", slopeSourceName( next ) );
    setMessage( buf );
  }

  void onNextTerrain()
  {
    g_terrain = (phys::TerrainType)( ( (int)g_terrain + 1 ) % (int)phys::TerrainType::COUNT );

    forAllEnvs( []( RobotDogEnv& e ) { e.setTerrainType( g_terrain ); } );

    restartActiveEpisode( true );
    reportDifficulty();
  }

  FuncKey g_k_faster  ( onFaster );
  FuncKey g_k_slower  ( onSlower );
  FuncKey g_k_mode    ( onToggleMode );
  FuncKey g_k_resid   ( onToggleResidual );
  FuncKey g_k_gait    ( onNextGait );
  FuncKey g_k_solver  ( onNextSolverType );
  FuncKey g_k_harder  ( onHarder );
  FuncKey g_k_easier  ( onEasier );
  FuncKey g_k_inc_substeps  ( onIncSubsteps );
  FuncKey g_k_dec_substeps  ( onDecSubsteps );
  FuncKey g_k_inc_vel_iter  ( onIncVelocityIterations );
  FuncKey g_k_dec_vel_iter  ( onDecVelocityIterations );
  FuncKey g_k_restart ( onRestart );
  FuncKey g_k_robot   ( onNextRobot );
  FuncKey g_k_fast    ( onFastForward );
  FuncKey g_k_save    ( onSave );
  FuncKey g_k_load    ( onLoad );
  FuncKey g_k_cam     ( onToggleCam );
  FuncKey g_k_wire    ( onToggleWire );
  FuncKey g_k_light   ( onToggleLight );
  FuncKey g_k_terrain ( onNextTerrain );
  FuncKey g_k_par_up  ( onParallelUp );
  FuncKey g_k_par_dn  ( onParallelDown );
  FuncKey g_k_sh_up   ( onShiftUp );
  FuncKey g_k_sh_dn   ( onShiftDown );
  FuncKey g_k_slope   ( onToggleSlope );
  FuncKey g_k_src     ( onToggleSlopeSource );
}


// ------------------------------------------------------------------------------------ main
int main( int argc, char** argv )
{
  if ( argc > 1 ) g_difficulty = (Real)atof( argv[1] );

  // Third argument: the number of robots = training threads. Default: every hardware thread but one,
  // which is left for the window, the GL driver and the OS.
  //
  // NOTE hardware_concurrency() counts LOGICAL cores. On a CPU with hyper-threading the physics gains maybe 20-30%
  // from the second thread of each core, not 2x - worth comparing "physical cores" against "logical - 1" once.
  g_robots = (int)std::thread::hardware_concurrency() - 1;

  if ( argc > 3 )
    g_robots = atoi( argv[3] );

  if ( g_robots < 1 )
    g_robots = 1;

  // Optional second argument: the terrain to start on, by name ("slope_up", "steps", ...).
  // Saves cycling through T every time you want to look at one particular case.
  if ( argc > 2 )
  {
    for ( int i = 0; i < (int)phys::TerrainType::COUNT; ++i )
    {
      char name[32];
      snprintf( name, sizeof( name ), "%s", phys::terrainTypeName( (phys::TerrainType)i ) );

      for ( char* c = name; *c; ++c )
      {
        if ( *c == ' ' )
          *c = '_';
      }

      if ( strcmp( name, argv[2] ) == 0 )
      {
        g_terrain = (phys::TerrainType)i;
        break;
      }
    }
  }

  gl::WindowParams wp;
  wp.title       = "ZygoCore - robot dog PPO";
  wp.width       = WINDOW_W;
  wp.height      = WINDOW_H;
  wp.clear_color = 0x0e1116;

  gl::init( argc, argv, wp, gl::Camera::Mode::D3 );

  // gl::init() does NOT switch lighting on - without this the terrain is a flat silhouette and
  // a hollow is indistinguishable from a bump.
  gl::enableLighting();

  // NOTE: the second argument is the view DIRECTION, not the point being looked at
  // (Camera::viewPoint() == pos + view * view_distance). Passing a point here aims the camera
  // at the sky and the scene renders empty, which is exactly what it looked like the first time.
  Vector3 cam_pos( -2.2, -2.2, 1.5 );
  Vector3 cam_dir = Vector3( 0.0, 0.0, 0.25 ) - cam_pos;
  cam_dir.normalize();

  gl::camera().setInitialVectors(
      cam_pos                      // behind, to the side and above
    , cam_dir
    , Vector3( 0.0, 0.0, 1.0 )
    , 3.2, 0.4, 40.0 );
  gl::camera().resetPosition();
  gl::camera().updateScreen(); // resetPosition() does not re-apply the projection by itself

  static gl::CameraController camera_controller( &gl::camera() );

  buildAll();

  gl::installStandardSimKeys( &g_clock );

  gl::addKeyProcessor( '+', &g_k_faster );
  gl::addKeyProcessor( '=', &g_k_faster );
  gl::addKeyProcessor( '-', &g_k_slower );
  gl::addKeyProcessor( 'e', &g_k_mode );    gl::addKeyProcessor( 'E', &g_k_mode );
  gl::addKeyProcessor( 'b', &g_k_resid );   gl::addKeyProcessor( 'B', &g_k_resid );
  gl::addKeyProcessor( 'g', &g_k_gait );    gl::addKeyProcessor( 'G', &g_k_gait );
  gl::addKeyProcessor( 's', &g_k_solver );  gl::addKeyProcessor( 'S', &g_k_solver );
  gl::addKeyProcessor( 'd', &g_k_easier );  gl::addKeyProcessor( 'D', &g_k_harder );
  gl::addKeyProcessor( 'r', &g_k_restart ); gl::addKeyProcessor( 'R', &g_k_restart );
  gl::addKeyProcessor( 'n', &g_k_robot );   gl::addKeyProcessor( 'N', &g_k_robot );
  gl::addKeyProcessor( 'f', &g_k_fast );    gl::addKeyProcessor( 'F', &g_k_fast );
  gl::addKeyProcessor( 'v', &g_k_save );    gl::addKeyProcessor( 'V', &g_k_save );
  gl::addKeyProcessor( 'l', &g_k_load );    gl::addKeyProcessor( 'L', &g_k_load );
  gl::addKeyProcessor( 'c', &g_k_cam );     gl::addKeyProcessor( 'C', &g_k_cam );
  gl::addKeyProcessor( 'w', &g_k_wire );    gl::addKeyProcessor( 'W', &g_k_wire );
  gl::addKeyProcessor( 't', &g_k_terrain ); gl::addKeyProcessor( 'T', &g_k_terrain );
  gl::addKeyProcessor( '1', &g_k_light );
  gl::addKeyProcessor( ']', &g_k_par_up );
  gl::addKeyProcessor( '[', &g_k_par_dn );
  gl::addKeyProcessor( '.', &g_k_inc_substeps );
  gl::addKeyProcessor( ',', &g_k_dec_substeps );
  gl::addKeyProcessor( '5', &g_k_inc_vel_iter );
  gl::addKeyProcessor( '4', &g_k_dec_vel_iter );
  gl::addKeyProcessor( '\'', &g_k_sh_up );
  gl::addKeyProcessor( ';', &g_k_sh_dn );
  gl::addKeyProcessor( '0', &g_k_slope );
  gl::addKeyProcessor( '9', &g_k_src );

  g_clock.setTicksPerFrame( 4 );
  g_clock.resume(); // SimClock starts paused by design

  gl::setDrawFunc( draw );
  gl::setIdleFunc( idle );

  gl::run();

  return 0;
}
