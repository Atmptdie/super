INCLUDE=/home/horoshevol/super/super
# LIBS=/usr/lib/x86_64-linux-gnu/openmpi/include/openmpi
# FLAGS=-fopenmp -lpthread -Wall -Wextra -pedantic --std=c++14 -O3 -Wno-cast-function-type
FLAGS=--std=c++14 -O3 -arch=sm_70 -Xptxas
USER_FLAGS=-DTESTMPI -DMPIOMP -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_GPU
GXX=nvcc
BUILD_DIR=./build
DEPS=initial.h

all: main.cpp $(DEPS)
	$(GXX) main.cpp -o $(BUILD_DIR)/main -I $(INCLUDE) $(FLAGS) $(USER_FLAGS)


cleanup:
	rm $(BUILD_DIR)/*