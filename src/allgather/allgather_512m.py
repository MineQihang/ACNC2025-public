'''
Written by @MineQihang
'''
import argparse
from msccl.language import *
from msccl.topologies import *
from msccl.language.collectives import AllGather

from utils import *


GPUS_PER_NODE = 8
NUM_GPUS = 128
PROTOCOL = "Simple"


def allgather_512m(size, channels, chunk_factor, protocol, seperate_channel=False):
    if seperate_channel:
        assert channels % 2 == 0, "channels must be even"
        channels = channels // 2
    topology = fully_connected(size)
    collective = AllGather(size, chunk_factor, False)
    with MSCCLProgram(f"allgather_simple", topology, collective, 1,
         protocol=protocol, threadblock_policy=ThreadblockPolicy.manual):
        
        node_num = size // GPUS_PER_NODE

        for src_rank in range(size):
            for i in range(chunk_factor):
                c = chunk(src_rank, Buffer.input, index=i, size=1)
                channel = (src_rank * chunk_factor + i) % channels
                c = c.copy(src_rank, Buffer.output, index=src_rank * chunk_factor + i, sendtb=channel, recvtb=channel, ch=channel)
        
        # inter-node ring
        for step in range(0, node_num - 1):
            for index in range(0, size):
                get_rank = lambda s : index + s * GPUS_PER_NODE if index + s * GPUS_PER_NODE < size else index + s * GPUS_PER_NODE - size
                rank = get_rank(step)
                next_rank = get_rank(step + 1)
                for i in range(chunk_factor):
                    new_index = index * chunk_factor + i
                    c = chunk(rank, Buffer.output, new_index, size=1)
                    channel = (index // GPUS_PER_NODE * chunk_factor + i) % channels
                    c = c.copy(next_rank, Buffer.output, new_index, sendtb=channel, recvtb=channel, ch=channel) 
        
        # intra-node ring
        for block in range(0, node_num):
            for step in range(0, GPUS_PER_NODE - 1):
                for index in range(0, size):
                    def get_rank(s):
                        t = index - block * GPUS_PER_NODE
                        if t < 0:
                            t += size
                        t = t + s
                        if (index - block * GPUS_PER_NODE + size + s) // GPUS_PER_NODE == (index - block * GPUS_PER_NODE + size) // GPUS_PER_NODE:
                            return t
                        else:
                            return t - GPUS_PER_NODE
                    
                    rank = get_rank(step)
                    next_rank = get_rank(step + 1)

                    def get_tb(idx, chunk_id):
                        return ((rank // GPUS_PER_NODE - idx // GPUS_PER_NODE + node_num) % node_num) * chunk_factor + chunk_id + channels
                            
                    for i in range(chunk_factor):
                        new_index = index * chunk_factor + i
                        c = chunk(rank, Buffer.output, new_index, size=1)
                        channel = (index // GPUS_PER_NODE * chunk_factor + i) % channels
                        if seperate_channel:
                            channel = channel + channels
                        tb = get_tb(index, i)
                        c = c.copy(next_rank, Buffer.output, new_index, sendtb=tb, recvtb=tb, ch=channel) 

        XML()
        # Check()



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--channels', default=16, type=int, help ='number of channels')
    parser.add_argument('--chunk_factor', default=16, type=int, help ='number of mini-chunks per chunk')
    args = parser.parse_args()
    allgather_512m(size=NUM_GPUS, channels=args.channels, chunk_factor=args.chunk_factor, protocol=PROTOCOL)
