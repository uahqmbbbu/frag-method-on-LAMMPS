CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -Iinclude
TARGET = pro2residue
TARGET2 = test_read
TARGET3 = test_topo
SRCDIR = src

SRCS = $(SRCDIR)/protein_pdb2residue.cpp
SRCS2 = $(SRCDIR)/test_read.cpp
SRCS3 = $(SRCDIR)/test_topo.cpp

all: $(TARGET) $(TARGET2) $(TARGET3)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(TARGET2): $(SRCS2)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(TARGET3): $(SRCS3)
	$(CXX) $(CXXFLAGS) -o $@ $^

clean:
	rm -f $(TARGET) $(TARGET2) $(TARGET3)

.PHONY: all clean
