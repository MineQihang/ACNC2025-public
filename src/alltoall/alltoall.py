'''
Written by @Chang-Yang-YC
'''
from msccl.language import *
from msccl.topologies import *
from msccl.language.collectives import AllReduce


group_size = 128
server_size = 16
chunk_factor = 8
chunk_num = group_size * chunk_factor
channels = 1
instances = 1
protocol = 'Simple'
topology = fully_connected(group_size)
collective = AllReduce(group_size, chunk_num, inplace=False)


def alltoall():
    with MSCCLProgram(f"alltoall_{channels}channels", topology, collective, instances,
            protocol=protocol, threadblock_policy=ThreadblockPolicy.auto):
        # 先在各个机内进行转置
        num_ranks_per_server = group_size // server_size
        for server_id in range(server_size):
            # 根据机器数将每个GPU里的块也划分为多个part,每个part有num_ranks_per_server个块
            for part_id in range(server_size):
                for row in range(num_ranks_per_server):
                    for col in range(num_ranks_per_server):
                        send_rank = server_id * num_ranks_per_server + row
                        recv_rank = server_id * num_ranks_per_server + col
                        send_buf_index = part_id * num_ranks_per_server + col
                        recv_buf_index = part_id * num_ranks_per_server + row
                        c = chunk(send_rank, Buffer.input, send_buf_index * chunk_factor, chunk_factor)
                        if server_id == part_id:
                            # 在同一台机器上迁移，不需要再跨机，直接写output
                            c.copy(recv_rank, Buffer.output, recv_buf_index * chunk_factor, ch=0)
                        else:
                            #还需要在不同的机器上迁移，写进scratch
                            c.copy(recv_rank, Buffer.scratch, recv_buf_index * chunk_factor, ch=0)
            
        # 然后组装chunk
        for server_id in range(server_size):
            for part_id in range(server_size):
                if server_id != part_id:
                    for rank in range(num_ranks_per_server):
                        send = server_id * num_ranks_per_server + rank
                        recv = part_id * num_ranks_per_server + rank
                        send_buf_index = part_id * num_ranks_per_server
                        recv_buf_index = server_id * num_ranks_per_server
                        chunk_splite = 2
                        gap = num_ranks_per_server // chunk_splite

                        for i in range(chunk_splite):
                            c = chunk(send, Buffer.scratch, (send_buf_index + i * gap) * chunk_factor, gap * chunk_factor)
                            c.copy(recv, Buffer.output, (recv_buf_index + i * gap) * chunk_factor, ch = i + 1)
        XML()


if __name__ == '__main__':
    alltoall()
