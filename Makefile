INCLUDE=/home/xoroleg/supercomputers/prj
LIBS=/usr/lib/x86_64-linux-gnu/openmpi/include/openmpi
FLAGS=-fopenmp -lpthread -Wall -Wextra -pedantic --std=c++14 -O3 -Wno-cast-function-type
USER_FLAGS=-DTESTMPI -DMPIPLAIN
GXX=mpic++
BUILD_DIR=./build
DEPS=initial.h

all: main.cpp $(DEPS)
	$(GXX) main.cpp -o $(BUILD_DIR)/main -I $(INCLUDE) -L $(LIBS) $(FLAGS) $(USER_FLAGS)


cleanup:
	rm $(BUILD_DIR)/*