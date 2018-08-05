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

For macOS we will hit an error related to encoding before training

```
RuntimeError: Error building extension 'enclib_gpu': [1/4] /usr/local/cuda/bin/nvcc -DTORCH_EXTENSION_NAME=enclib_gpu -I/anaconda3/lib/python3.6/site-packages/torch/lib/include -I/anaconda3/lib/python3.6/site-packages/torch/lib/include/TH -I/anaconda3/lib/python3.6/site-packages/torch/lib/include/THC -I/usr/local/cuda/include -I/anaconda3/include/python3.6m --compiler-options '-fPIC' -std=c++11 -c /anaconda3/lib/python3.6/site-packages/encoding/lib/gpu/roi_align_kernel.cu -o roi_align_kernel.cuda.o
[2/4] /usr/local/cuda/bin/nvcc -DTORCH_EXTENSION_NAME=enclib_gpu -I/anaconda3/lib/python3.6/site-packages/torch/lib/include -I/anaconda3/lib/python3.6/site-packages/torch/lib/include/TH -I/anaconda3/lib/python3.6/site-packages/torch/lib/include/THC -I/usr/local/cuda/include -I/anaconda3/include/python3.6m --compiler-options '-fPIC' -std=c++11 -c /anaconda3/lib/python3.6/site-packages/encoding/lib/gpu/syncbn_kernel.cu -o syncbn_kernel.cuda.o
[3/4] /usr/local/cuda/bin/nvcc -DTORCH_EXTENSION_NAME=enclib_gpu -I/anaconda3/lib/python3.6/site-packages/torch/lib/include -I/anaconda3/lib/python3.6/site-packages/torch/lib/include/TH -I/anaconda3/lib/python3.6/site-packages/torch/lib/include/THC -I/usr/local/cuda/include -I/anaconda3/include/python3.6m --compiler-options '-fPIC' -std=c++11 -c /anaconda3/lib/python3.6/site-packages/encoding/lib/gpu/encoding_kernel.cu -o encoding_kernel.cuda.o
[4/4] c++ operator.o encoding_kernel.cuda.o syncbn_kernel.cuda.o roi_align_kernel.cuda.o -shared -L/usr/local/cuda/lib64 -lcudart -undefined dynamic_lookup -o enclib_gpu.so
FAILED: enclib_gpu.so 
c++ operator.o encoding_kernel.cuda.o syncbn_kernel.cuda.o roi_align_kernel.cuda.o -shared -L/usr/local/cuda/lib64 -lcudart -undefined dynamic_lookup -o enclib_gpu.so
ld: warning: directory not found for option '-L/usr/local/cuda/lib64'
ld: library not found for -lcudart
clang: error: linker command failed with exit code 1 (use -v to see invocation)
ninja: build stopped: subcommand failed.
```

QUICK HACK: Force the path
```
ln -s /Developer/NVIDIA/CUDA-9.0/lib /usr/local/cuda/lib64
```

Next we hit an error related to torchvision:

```
Traceback (most recent call last):
  File "train_mobile_custom.py", line 15, in <module>
    from models.rfmobilenetv2plus import RFMobileNetV2Plus
  File "/Users/dhirvonen/devel/LightNet/models/rfmobilenetv2plus.py", line 6, in <module>
    from modules import SCSEBlock, InPlaceABN, InPlaceABNWrapper, RFBlock
  File "/Users/dhirvonen/devel/LightNet/modules/__init__.py", line 4, in <module>
    from . context_encode import ContextEncodeInplaceABN, ContextEncodeDropInplaceABN
  File "/Users/dhirvonen/devel/LightNet/modules/context_encode.py", line 4, in <module>
    import encoding
  File "/anaconda3/lib/python3.6/site-packages/encoding/__init__.py", line 13, in <module>
    from . import nn, functions, dilated, parallel, utils, models, datasets
  File "/anaconda3/lib/python3.6/site-packages/encoding/utils/__init__.py", line 16, in <module>
    from .presets import load_image
  File "/anaconda3/lib/python3.6/site-packages/encoding/utils/presets.py", line 5, in <module>
    import torchvision.transforms as transform
ModuleNotFoundError: No module named 'torchvision'
```

Install torchvision
```
conda install torchvision -c pytorch
```