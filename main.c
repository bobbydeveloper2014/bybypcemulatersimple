#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>

#define NUM_REGS 8
#define RAM_SIZE (256*1024*1024) // 1GB

typedef struct MyGPU {
    int32_t shaderRegs[4];
    int32_t framebuffer[16];
} MyGPU;

typedef struct Neuron {
    float potential;
    float threshold;
    bool spike;
} Neuron;

typedef struct Synapse {
    float weight;
    Neuron* pre;
    Neuron* post;
} Synapse;

typedef struct MyAI {
    Neuron* neurons;
    int num_neurons;
    Synapse* synapses;
    int num_synapses;
} MyAI;

typedef struct MyCPU {
    int32_t regs[NUM_REGS];
    uint32_t pc;
    int32_t* memory;
    float* radioBus;
    int radioLen;
    int bbitBus[32];
    MyGPU gpu;
    MyAI ai;
} MyCPU;

void aiStep(MyAI* ai) {
    for(int i=0;i<ai->num_synapses;i++)
        ai->synapses[i].post->potential += (ai->synapses[i].pre->spike ? 1.0f : 0.0f)*ai->synapses[i].weight;
    for(int i=0;i<ai->num_neurons;i++){
        if(ai->neurons[i].potential >= ai->neurons[i].threshold){
            ai->neurons[i].spike = true;
            ai->neurons[i].potential = 0.0f;
        }else ai->neurons[i].spike = false;
    }
}

void gpuExecute(MyGPU* gpu, uint32_t instr) {
    uint8_t opcode = instr >> 24;
    switch(opcode){
        case 0x20: gpu->shaderRegs[0] = gpu->shaderRegs[1]+gpu->shaderRegs[2]; break;
        case 0x21: gpu->framebuffer[0] = gpu->shaderRegs[0]; break;
        default: break;
    }
}

void cpuStep(MyCPU* cpu){
    uint32_t instr = cpu->memory[cpu->pc++];
    uint8_t opcode = instr >> 24;
    switch(opcode){
        case 0x01: cpu->regs[0] = cpu->regs[1]+cpu->regs[2]; break;
        case 0x02: cpu->regs[0] = cpu->regs[1]-cpu->regs[2]; break;
        case 0x10: cpu->radioBus[cpu->radioLen++] = sinf((float)cpu->regs[0]); break;
        case 0x11: if(cpu->radioLen>0) cpu->regs[0]=(int32_t)cpu->radioBus[--cpu->radioLen]; break;
        case 0x20: case 0x21: gpuExecute(&cpu->gpu, instr); break;
        case 0x30: aiStep(&cpu->ai); break;
        default: break;
    }
}

int main(){
    MyCPU cpu;
    memset(&cpu,0,sizeof(cpu));
    cpu.memory = calloc(RAM_SIZE,sizeof(int32_t));
    cpu.radioBus = calloc(1024,sizeof(float));
    cpu.ai.num_neurons = 5;
    cpu.ai.neurons = calloc(cpu.ai.num_neurons,sizeof(Neuron));
    cpu.ai.num_synapses = 4;
    cpu.ai.synapses = calloc(cpu.ai.num_synapses,sizeof(Synapse));
    for(int i=0;i<cpu.ai.num_synapses;i++){
        cpu.ai.synapses[i].pre = &cpu.ai.neurons[i];
        cpu.ai.synapses[i].post = &cpu.ai.neurons[i+1];
        cpu.ai.synapses[i].weight = 0.5f;
    }
    cpu.memory[0]=0x01010202;
    cpu.memory[1]=0x10000000;
    cpu.memory[2]=0x30000000;
    for(int i=0;i<3;i++) cpuStep(&cpu);
    printf("CPU regs[0]=%d\n", cpu.regs[0]);
    printf("GPU framebuffer[0]=%d\n", cpu.gpu.framebuffer[0]);
    for(int i=0;i<cpu.ai.num_neurons;i++)
        printf("Neuron %d spike=%d\n", i, cpu.ai.neurons[i].spike);
    free(cpu.memory);
    free(cpu.radioBus);
    free(cpu.ai.neurons);
    free(cpu.ai.synapses);
    return 0;
}
