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

Install addition repositories
* https://github.com/ansleliu/LightNet/issues/4
* pytorch-encoding: http://hangzh.com/PyTorch-Encoding/notes/compile.html

```
git clone https://github.com/zhanghang1989/PyTorch-Encoding && cd PyTorch-Encoding
python setup.py install
```