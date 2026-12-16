#include "parking_avm_grid.hpp"

#include <chrono>
#include <fstream>
#include <iterator>
#include <stdexcept>

using namespace perception::surround;
namespace fs = std::filesystem;

void Check(bool success)
{
  if (!success) throw std::runtime_error("LiDAR grid check failed");
}

std::string Bytes(const fs::path& path)
{
  std::ifstream input(path,std::ios::binary);
  return {std::istreambuf_iterator<char>(input),{}};
}

int main()
{
  const auto root = fs::temp_directory_path() /
      ("parkocc-grid-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directory(root);
  struct Cleanup {
    fs::path root;
    ~Cleanup() { std::error_code error; fs::remove_all(root,error); }
  } cleanup{root};

  const auto path = root / "lidar-grid.json";
  std::ofstream(path) << R"({"width":3,"height":2,"resolution_m":0.2,
    "columns":[[0,true,[20,310]],[1,true,[0,601,2650]],[3,false,[480]],[5,false,[2081]]]})";
  const auto grid = ReadAvmGrid(path);
  const std::vector<std::uint8_t> expected{kMapObstacle,kMapFloor,kMapUnknown,kMapObstacle,kMapUnknown,kMapUnknown};
  Check(grid.Classify(200,500) == expected);
  Check(grid.Classify(600,1600) ==
        std::vector<std::uint8_t>{kMapFloor,kMapObstacle,kMapUnknown,kMapUnknown,kMapUnknown,kMapUnknown});
  const auto saved = ExportAvmGrid(root,grid,expected,120,200,500,"test frame");
  const auto pgm = Bytes(saved / "map.pgm");
  const std::string header = "P5\n2 3\n255\n";
  Check(pgm.substr(0,header.size()) == header);
  Check(std::vector<std::uint8_t>(pgm.begin()+header.size(),pgm.end()) ==
        std::vector<std::uint8_t>{kMapObstacle,kMapObstacle,kMapUnknown,kMapFloor,kMapUnknown,kMapUnknown});
  const auto yaml = Bytes(saved / "map.yaml");
  Check(yaml.find("mode: trinary") != std::string::npos);
  Check(yaml.find("resolution: 0.200000") != std::string::npos);
  Check(yaml.find("origin: [-0.200000, -0.300000, 0.0]") != std::string::npos);
  Check(Bytes(saved / "source.json").find("\"recorded_frame\": 120") != std::string::npos);
}
