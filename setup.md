```
cd LightNet
```

After some patches (on macOS we need to specify gcc to avoid `-std=c99` errors introduced by pytorch code):
```
(cd modules && ./build.sh && CC=gcc-7 CXX=g++-7 python build.py)
```

Add local directories so modules can be referenced:
```
for i in datasets/ deploy/ models/ modules/ net_viz/ scripts/; do export PYTHONPATH="${PWD}/${i}:${PYTHONPATH}"; echo $i; done
```

Install PyTorch-Encoding as discussed here https://github.com/ansleliu/LightNet/issues/4
```
git clone https://github.com/zhanghang1989/PyTorch-Encoding && cd PyTorch-Encoding

# Update sources as described here https://github.com/zhanghang1989/PyTorch-Encoding/issues/70#issuecomment-407326817
find ./ -name "*.cu" | xargs sed -i .tmp -E 's|at\:\:globalContext\(\).getCurrentCUDAStream|at::cuda::getCurrentCUDAStream|g'
CC=gcc-7 CXX=g++-7 python setup.py install
```