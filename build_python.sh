cmake -S python -B python/build \
  -Dpybind11_DIR="$(/home/xingwei/miniconda3/bin/python -m pybind11 --cmakedir)"
cmake --build python/build
