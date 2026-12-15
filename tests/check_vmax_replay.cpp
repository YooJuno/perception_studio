#include "vmax_plans.hpp"

#include <stdexcept>

using namespace perception::rollout;

static void Check(bool value)
{
  if (!value) throw std::runtime_error("V-Max replay invariant failed");
}

int main()
{
  using Json = nlohmann::json;
  Plan example;
  example.paths[7][1] = {2.f, 3.f};
  example.scores[7] = .9;
  Json data{{"chosen", 7u}, {"paths", example.paths}, {"scores", example.scores}, {"braking", true}};
  Box preview_ego{};
  preview_ego.pose = {10.f, 20.f, 1.57079633f, 0.f, 0.f};
  const auto plan = ReadPlan(data, preview_ego);
  Check(plan.chosen == 7 && plan.braking && std::abs(plan.paths[7][1][0] - 7.f) < 1e-5f &&
        std::abs(plan.paths[7][1][1] - 22.f) < 1e-5f);
  const auto rejected = [&](Json invalid) {
    try { ReadPlan(invalid, preview_ego); } catch (const std::runtime_error&) { return true; }
    return false;
  };
  data["chosen"] = 6u;
  Check(rejected(data));
  data["chosen"] = 7u;
  data["paths"].erase(0);
  Check(rejected(data));
  Policies paths;
  Check(CommonSteps(paths) == 0 && !ExpertADE(paths, 1));
  paths[0].resize(5);
  paths[1].resize(3);
  paths[2].resize(4);
  paths[1][0].overlap = 1.;
  Check(!FirstEvent(paths[1]));
  paths[1][2].offroad = 1.;
  paths[2][1].red_light = 1.;
  paths[2][3].overlap = 1.;
  Check(FirstEvent(paths[1]) == 2 && FirstEvent(paths[2]) == 1);
  paths[1][0].ego.pose[0] = 100.f;
  paths[1][1].ego.pose = {3.f, -4.f, 0.f, 0.f, 0.f};
  paths[2][3].ego.pose[0] = 100.f;
  Check(CommonSteps(paths) == 2 && !ExpertADE(paths, 0));
  Check(ExpertADE(paths, 1) == 2.5 && ExpertADE(paths, 2) == 0.);
  paths[0].resize(1);
  Check(!ExpertADE(paths, 1));

  const Box ego{{0, 0, 0, 4, 2}};
  const Box edge{{4, 0, 0, 4, 2}};
  const Box crossing{{0, 2.5f, 1.5707963f, 4, 2}};
  const Box diagonal{{2.9f, 2.f, -.785398f, 4, 1}};
  Check(!Intersects(ego, edge));
  Check(Intersects(ego, crossing) && Intersects(crossing, ego));
  Check(!Intersects(ego, diagonal) && !Intersects(diagonal, ego));
  Playback replay;
  replay.Play(2, 0.);
  replay.Tick(.09);
  Check(replay.step == 0);
  replay.Tick(.1);
  Check(replay.step == 1);
  replay.Tick(.21);
  Check(!replay.until && replay.step == 2);
  replay.Play(2, 1.);
  Check(replay.step == 0);
  replay.Seek(1);
  replay.Tick(2.);
  Check(!replay.until && replay.step == 1);
}
