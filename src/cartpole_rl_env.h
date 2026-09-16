#pragma once

// cartpole::Env behind the zygo::rl::IEnvironment interface, in two flavours.
//
// The continuous flavour exists to exercise the gaussian policy path end to end before that path
// is pointed at twelve robot joints. Same physics, same reward, same termination - the only
// difference is that the force is a real number instead of one of six presets.

#include "cartpole_env.h"
#include <zygo/ai/rl/environment.h>

using namespace zygo;


class CartPoleRlEnv : public rl::IEnvironment
{
private:
  cartpole::Env env;
  bool continuous;

public:
  explicit CartPoleRlEnv( bool continuous )
    : continuous ( continuous )
  {}

  virtual int obsSize     () const { return cartpole::OBS_SIZE; }
  virtual int actionSize  () const { return continuous ? 1 : cartpole::ACTION_COUNT; }
  virtual bool isContinuous() const { return continuous; }

  virtual Real actionLimit( int ) const { return REAL_ONE; } // force = action * FORCE_MAGNITUDE

  virtual void reset( Real* out_obs ) { env.reset( out_obs ); }

  virtual rl::StepResult step( Real const* action, Real* out_obs )
  {
    rl::StepResult res;

    bool done = false;

    if ( continuous )
      env.stepForce( action[0] * cartpole::FORCE_MAGNITUDE, (Real)0.02, out_obs, res.reward, done );
    else
      env.step( (int)action[0], (Real)0.02, out_obs, res.reward, done );

    res.terminated = done;
    res.truncated  = false; // the trainer applies the step limit itself

    return res;
  }

  virtual Real stepTime() const { return (Real)0.02; }

  cartpole::Env const& cart() const { return env; }
};
