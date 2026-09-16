#pragma once

// The same cart-pole as models/cartpole/phys, minus the drawing, wrapped in the small interface
// an RL trainer actually needs: reset() -> observation, step(action) -> observation, reward, done.
//
// The split matters more than it looks. Right now the environment and the network live in one class
// (CartpoleNN owns a CartPole), so the training code cannot be pointed at a different environment -
// which is precisely what has to happen when the robot dog arrives.

#include <zygo/core/types.h>
#include <zygo/random/random.h>
#include <zygo/math/common/scalar.h>
#include <zygo/math/common/consts.h>
#include <cmath>

using namespace zygo;


namespace cartpole {

const Real GRAVITY          = (Real)9.81;

const Real MASS_CART        = (Real)1.0;
const Real MASS_POLE        = (Real)0.1;
const Real TOTAL_MASS       = MASS_CART + MASS_POLE;
const Real POLE_HALF_LEN    = (Real)0.5;

const Real FORCE_MAGNITUDE  = (Real)30.0;

const Real MAX_ANGLE        = (Real)PI / (Real)3.0;
const Real MAX_DISTANCE     = (Real)3.5;
const Real MAX_SPEED        = (Real)5.0;
const Real MAX_ANGLE_SPEED  = (Real)PI * (Real)2.0;

const Real MAX_INITIAL_DISTANCE     = (Real)0.05;
const Real MAX_INITIAL_SPEED        = (Real)0.05;
const Real MAX_INITIAL_ANGLE        = (Real)PI / (Real)64.0;
const Real MAX_INITIAL_ANGLE_SPEED  = (Real)PI / (Real)64.0;

const int  OBS_SIZE     = 4;
const int  ACTION_COUNT = 6; // -3 -2 -1 +1 +2 +3, as before


class Env
{
private:
  Real x, vx, theta, theta_v;

public:
  Env() { reset( nullptr ); }

  void reset( Real* obs )
  {
    x       = Random::rand( -MAX_INITIAL_DISTANCE   , MAX_INITIAL_DISTANCE    );
    vx      = Random::rand( -MAX_INITIAL_SPEED      , MAX_INITIAL_SPEED       );
    theta   = Random::rand( -MAX_INITIAL_ANGLE      , MAX_INITIAL_ANGLE       );
    theta_v = Random::rand( -MAX_INITIAL_ANGLE_SPEED, MAX_INITIAL_ANGLE_SPEED );

    if ( obs )
      fillObs( obs );
  }

  inline Real posX    () const { return x;       }
  inline Real velX    () const { return vx;      }
  inline Real angle   () const { return theta;   }
  inline Real angleVel() const { return theta_v; }

  void fillObs( Real* obs ) const
  {
    obs[0] = x       / MAX_DISTANCE;
    obs[1] = vx      / MAX_SPEED;
    obs[2] = theta   / MAX_ANGLE;
    obs[3] = theta_v / MAX_ANGLE_SPEED;
  }

  // action_idx in [0, ACTION_COUNT)
  void step( int action_idx, Real dt, Real* out_obs, Real& out_reward, bool& out_done )
  {
    int power = action_idx - 3;
    if ( power >= 0 )
      ++power;

    Real force = REAL_ZERO;
    switch ( power )
    {
    case -3: force = -FORCE_MAGNITUDE;                       break;
    case -2: force = -FORCE_MAGNITUDE * (Real)2 / (Real)3;   break;
    case -1: force = -FORCE_MAGNITUDE           / (Real)3;   break;
    case  1: force =  FORCE_MAGNITUDE           / (Real)3;   break;
    case  2: force =  FORCE_MAGNITUDE * (Real)2 / (Real)3;   break;
    case  3: force =  FORCE_MAGNITUDE;                       break;
    default: force = REAL_ZERO;                              break;
    }

    stepForce( force, dt, out_obs, out_reward, out_done );
  }

  // Continuous version: the force is given directly.
  void stepForce( Real force, Real dt, Real* out_obs, Real& out_reward, bool& out_done )
  {
    const Real cos_theta = std::cos( theta );
    const Real sin_theta = std::sin( theta );
    const Real mL = MASS_POLE * POLE_HALF_LEN;

    const Real temp    = ( force + mL * sqr( theta_v ) * sin_theta ) / TOTAL_MASS;
    const Real a_theta = ( GRAVITY * sin_theta - cos_theta * temp )
                       / ( POLE_HALF_LEN * ( (Real)4 / (Real)3 - MASS_POLE * sqr( cos_theta ) / TOTAL_MASS ) );
    const Real ax      = temp - mL * a_theta * cos_theta / TOTAL_MASS;

    x       += dt * vx;
    vx      += dt * ax;
    theta   += dt * theta_v;
    theta_v += dt * a_theta;

    out_done   = ( std::fabs( theta ) >= MAX_ANGLE ) || ( std::fabs( x ) >= MAX_DISTANCE );
    out_reward = out_done ? (Real)-1.0 : (Real)1.0;

    fillObs( out_obs );
  }
};

} // namespace cartpole
