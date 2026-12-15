FROM debian:bookworm-slim AS runtime
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    libtbb12 liblz4-1 libgomp1 libpcl-io1.13 libpcl-kdtree1.13 libgoogle-glog0v6 \
    && rm -rf /var/lib/apt/lists/*

FROM runtime AS build
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    ca-certificates git cmake make g++ pkg-config libtbb-dev liblz4-dev liblzf-dev \
    libboost-dev libeigen3-dev libgoogle-glog-dev \
    && mkdir -p /headers /packages \
    && cd /packages && apt-get download libpcl-dev libflann-dev \
    && for package in ./*.deb; do dpkg-deb -x "$package" /headers; done

ARG DUFOMAP_REVISION
ARG UFOMAP_REVISION
ARG BENCHMARK_REVISION
RUN git init -q /dufomap && git -C /dufomap fetch -q --depth=1 https://github.com/KTH-RPL/dufomap.git "$DUFOMAP_REVISION" \
    && git -C /dufomap checkout -q --detach FETCH_HEAD \
    && git -C /dufomap submodule update --init --depth=1 \
    && test "$(git -C /dufomap/ufomap rev-parse HEAD)" = "$UFOMAP_REVISION" \
    && cmake -S /dufomap -B /build/dufomap -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /build/dufomap -j 4

RUN git init -q /benchmark \
    && git -C /benchmark fetch -q --depth=1 https://github.com/KTH-RPL/DynamicMap_Benchmark.git "$BENCHMARK_REVISION" \
    && git -C /benchmark checkout -q --detach FETCH_HEAD \
    && g++ -O3 -std=c++17 -I/headers/usr/include/pcl-1.13 -I/headers/usr/include -I/usr/include/eigen3 \
       /benchmark/scripts/cpp/export_eval_pcd.cpp -o /build/export_eval_pcd \
       -l:libpcl_io.so.1.13 -l:libpcl_kdtree.so.1.13 -l:libpcl_common.so.1.13 -lglog

FROM runtime
COPY --from=build /build/dufomap/dufomap_run-1.0.0 /usr/local/bin/dufomap_run
COPY --from=build /build/dufomap/ufomap/libMap.so.2.0.0 /usr/local/lib/libMap.so.2
COPY --from=build /build/export_eval_pcd /usr/local/bin/
COPY --from=build /dufomap/assets/config.toml /opt/dufomap.toml
COPY --from=build /dufomap/LICENSE /opt/dufomap-license.txt
COPY --from=build /benchmark/LICENSE /opt/benchmark-license.txt
RUN ldconfig
