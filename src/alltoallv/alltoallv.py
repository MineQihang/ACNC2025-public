'''
Written by @BeAHappyMan
'''
from msccl.language import *
from msccl.topologies import *
from msccl.language.collectives import AllReduce
import csv


CHUNK_SIZE = 4


def read_matrix(file_path, isv = True):
    send_matrix = []
    if isv:
        with open(file_path, "r") as f:
            csv_reader = csv.reader(f)
            for row in csv_reader:
                data = [int(d)//CHUNK_SIZE for d in row]
                send_matrix.append(data)
    else:
        for i in range(128):
            t = []
            for j in range(128):
                t.append(8)
            send_matrix.append(t)
    group_size = len(send_matrix)
    n = 128
    block_size = 8
    first_trans_matrix = [[0] * n for _ in range(n)]
    for i in range(0, n, block_size):       # 按块遍历行：步长为8
        for j in range(0, n, block_size):   # 按块遍历列：步长为8
            # 处理当前8x8块
            for x in range(block_size):      # 块内行索引
                for y in range(block_size):  # 块内列索引
                    # 将原块中(x, y)转置到新块的(y, x)位置
                    first_trans_matrix[i + y][j + x] = send_matrix[i + x][j + y]

    final_trans_matrix = [
        [send_matrix[send_rank][recv_rank] for send_rank in range(n)]
        for recv_rank in range(n)]
    
    return group_size, send_matrix, first_trans_matrix, final_trans_matrix


group_size, send_matrix, first_trans_matrix, final_trans_matrix = read_matrix("a2av-128.csv", True)


chunk_num = sum(send_matrix[0])
channels = 1
instances = 1
protocol = 'Simple'
topology = fully_connected(group_size)
collective = AllReduce(group_size, chunk_num, inplace=False)
comm_size = 1024
per_chunk_size = comm_size // chunk_num
max_size_persend = 4
max_chunk_persend = max_size_persend // per_chunk_size
gpu_per_node = 8
gpu_per_block = 8
gpu_buffer = []
res = [[] for i in range(128)]


def init():
    for i in range(128):
        gpu_buffer.append({
            "scratch": [""] *100000,
            "input": [""] *chunk_num,
            "output": [""] *chunk_num
        })
    for i in range(128):
        for j in range(128):
            before = sum(send_matrix[i][:j])
            for k in range(before, before + send_matrix[i][j]):
                gpu_buffer[i]["input"][k] = f"data_{i}_{j}_{k-before}"
    for receive_rank in range(128):
        for send_rank in range(128):
            k = send_matrix[send_rank][receive_rank]
            for i in range(k):
                res[receive_rank].append(f"data_{send_rank}_{receive_rank}_{i}")

def move(src_rank, src_buffer, src_start, src_size, dst_rank, dst_buffer, dst_start):
    for i in range(src_size):
        assert gpu_buffer[src_rank][src_buffer][src_start + i] != "", f"{src_rank}, {src_buffer}, {src_start}, {src_size}"
        assert gpu_buffer[dst_rank][dst_buffer][dst_start + i] == "", f"{dst_rank}, {dst_buffer}, {dst_start}, {src_size}, {gpu_buffer[dst_rank][dst_buffer][dst_start + i]}, {src_rank}, {src_buffer}, {src_start}"
        # if gpu_buffer[src_rank][src_buffer][src_start + i] == "data_0_0_1":
        #     print(src_rank, src_buffer, src_start, src_size, dst_rank, dst_buffer, dst_start)
        gpu_buffer[dst_rank][dst_buffer][dst_start + i] = gpu_buffer[src_rank][src_buffer][src_start + i]

def check_res():
    for i in range(128):
        for j in range(chunk_num):
            if res[i][j] != gpu_buffer[i]["output"][j]:
                assert False, f"Mismatch at {i}, {j}: {res[i][j]} != {gpu_buffer[i]['output'][j]}"

def best_split_point(_list, a, b):
    # 计算前缀和
    prefix = [0]
    for x in _list:
        prefix.append(prefix[-1] + x)

    total = prefix[b] - prefix[a]
    best_c, best_diff = None, float('inf')

    # 枚举分割点
    for c in range(a + 1, b):  # 至少保证两边都有元素
        left = prefix[c] - prefix[a]
        right = total - left
        diff = abs(left - right)
        if diff < best_diff:
            best_diff = diff
            best_c = c

    return best_c

def alltoallv():
    with MSCCLProgram(f"alltoall_{channels}channels", topology, collective, instances,
         protocol=protocol, threadblock_policy=ThreadblockPolicy.auto):
        # 转置
        block_num = int(group_size / gpu_per_block)

        for block_x in range(block_num):
            for block_y in range(block_num):
                for local_gpu_x in range(gpu_per_block):
                    for local_gpu_y in range(gpu_per_block):
                        send_rank = block_x * gpu_per_block + local_gpu_x
                        receive_rank = block_y * gpu_per_block + local_gpu_y
                        send_buf_index = sum(send_matrix[send_rank][:receive_rank])
                        buf_size = send_matrix[send_rank][receive_rank]
                        c = chunk(send_rank, Buffer.input, send_buf_index, buf_size)
                        if block_x == block_y:
                            recv_buf_index = sum(final_trans_matrix[receive_rank][:send_rank])
                            c.copy(receive_rank, Buffer.output, recv_buf_index, ch=0)
                            move(send_rank, "input", send_buf_index, buf_size, receive_rank, "output", recv_buf_index)
                        else:
                            scratch_rank = block_x * gpu_per_block + local_gpu_y
                            scratch_buffer_end = block_y * gpu_per_block + local_gpu_x
                            recv_buf_index = sum(first_trans_matrix[scratch_rank][:scratch_buffer_end])
                            c.copy(scratch_rank, Buffer.scratch, recv_buf_index, ch= 0)
                            move(send_rank, "input", send_buf_index, buf_size, scratch_rank, "scratch", recv_buf_index)
        # 同轨传输
        for x in range(block_num):
            for y in range(block_num):
                if x==y: continue
                for rank in range(gpu_per_block):
                    send_rank = x * gpu_per_block + rank
                    receive_rank = y * gpu_per_block + rank

                    send_buf_index_1 = sum(first_trans_matrix[send_rank][:y*gpu_per_block])
                    send_buf_index_2 = sum(first_trans_matrix[send_rank][:int((y+0.5)*gpu_per_block)])

                    buf_size_1 = sum(first_trans_matrix[send_rank][y*gpu_per_block:int((y+0.5)*gpu_per_block)])
                    buf_size_2 = sum(first_trans_matrix[send_rank][int((y+0.5)*gpu_per_block):(y+1)*gpu_per_block])

                    assert buf_size_1 <72 and buf_size_2 < 72, f"buf_size_1: {buf_size_1}, buf_size_2: {buf_size_2}"
                    recv_buf_index_1 = sum(final_trans_matrix[receive_rank][:x*gpu_per_block])
                    recv_buf_index_2 = sum(final_trans_matrix[receive_rank][:x*gpu_per_block]) + buf_size_1

                    c = chunk(send_rank, Buffer.scratch, send_buf_index_1, buf_size_1)
                    c.copy(receive_rank, Buffer.output, recv_buf_index_1, ch= 1)
                    move(send_rank, "scratch", send_buf_index_1, buf_size_1, receive_rank, "output", recv_buf_index_1)

                    c = chunk(send_rank, Buffer.scratch, send_buf_index_2, buf_size_2)
                    c.copy(receive_rank, Buffer.output, recv_buf_index_2, ch= 2)
                    move(send_rank, "scratch", send_buf_index_2, buf_size_2, receive_rank, "output", recv_buf_index_2)

                   
        XML()


if __name__ == '__main__':
    init()
    alltoallv()
    check_res()
