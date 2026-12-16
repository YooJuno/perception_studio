#include "parking_avm_measurements.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

using namespace perception::surround;
namespace fs = std::filesystem;
using Json = nlohmann::json;

void Check(bool condition)
{
  if (!condition) throw std::runtime_error("Camera alignment measurement check failed");
}

int main()
{
  const auto root = fs::temp_directory_path() /
      ("parking-measurements-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  struct Cleanup {
    fs::path root;
    ~Cleanup() { std::error_code error; fs::remove_all(root, error); }
  } cleanup{root};

  const auto report = Json::parse(R"({
    "source":"/data/parking/surround.json","input_digest":"manifest-a","frame_count":30,
    "pairs":[{"cameras":["front","left"]},{"cameras":["front","right"]},
             {"cameras":["back","left"]},{"cameras":["back","right"]}]
  })");
  const auto folder = AvmMeasurementsPath(root, report);
  auto other = report;
  other["source"] = "/other/parking/surround.json";
  Check(AvmMeasurementsPath(root, other) != folder);
  other = report;
  other["input_digest"] = "manifest-b";
  Check(AvmMeasurementsPath(root, other) != folder);
  Check(LoadAvmMeasurements(folder).empty());

  AvmMeasurement first{{},2,0,{{{11.5f,23.f},{14.5f,27.f}}},std::string(64,'a'),4.25};
  AvmMeasurement second{{},7,3,{{{13.f,24.f},{12.f,25.f}}}};
  const auto secondId = SaveAvmMeasurement(folder, second, report);
  const auto firstId = SaveAvmMeasurement(folder, first, report);
  Check(SaveAvmMeasurement(folder, first, report) == firstId);
  std::ofstream(folder / (std::string(64,'b') + ".json")) << "invalid";
  const auto rows = LoadAvmMeasurements(folder);
  Check(rows.size() == 2 && rows[0].id == firstId && rows[1].id == secondId);
  Check(rows[0].frame == first.frame && rows[0].pair == first.pair && rows[0].points == first.points);
  Check(rows[0].frameDigest == first.frameDigest && rows[0].exposureGap == first.exposureGap);
  Check(rows[0].Distance() == 5. && rows[1].exposureGap == -1.);
  const auto csv = AvmMeasurementsCsv(rows, report);
  Check(csv.find("3,front,left,11.500,23.000,14.500,27.000,3.000,4.000,5.000,4.250\n") != std::string::npos);
  Check(csv.find("8,back,right,13.000,24.000,12.000,25.000,-1.000,1.000,1.414,\n") != std::string::npos);
  RemoveAvmMeasurement(folder, rows[0]);
  const auto remaining = LoadAvmMeasurements(folder);
  Check(remaining.size() == 1 && remaining[0].id == secondId);
}
