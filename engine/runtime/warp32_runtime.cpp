#include "cuda_runtime.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>
#ifdef WARP32_QEMU
#include "warp32_qemu_transport.h"
#endif

namespace {
struct Allocation { uint32_t base,words,bytes; bool live; };
std::vector<Allocation> allocations;
std::vector<uint32_t> memory;
const void *registered=nullptr;
std::string module,bridge;
std::string runtime_directory;
std::vector<int> parameter_kinds; // 0=i32, 1=read pointer, 2=write, 3=atomic readwrite.
const char *registered_module=nullptr,*registered_bridge=nullptr;
const char *registered_directory=nullptr;
int registered_kinds[8];unsigned registered_count=0,registered_words=0;
unsigned registered_block_threads=32;
bool initialized=false;
unsigned scratch_base=0,launch_number=0;
cudaError_t last_error=cudaSuccess;
dim3 pending_grid,pending_block;
size_t pending_shared=0;cudaStream_t pending_stream=nullptr;
bool pending=false;
std::vector<unsigned char> legacy_arguments;
struct LegacyArg {size_t offset,size;};std::vector<LegacyArg> legacy_layout;
cudaError_t error(cudaError_t e) {last_error=e;return e;}
void initialize() {
  if(initialized || !registered)return;
  module=registered_module;bridge=registered_bridge;
  runtime_directory=registered_directory;
  parameter_kinds.assign(registered_kinds,registered_kinds+registered_count);
  memory.assign(registered_words,0xdeadbeef);initialized=true;
}
Allocation *find(const void *p,size_t bytes) {
  uintptr_t address=reinterpret_cast<uintptr_t>(p);
  for(auto &a:allocations) if(a.live && address>=a.base*4ull && address-a.base*4ull<a.bytes && bytes<=a.bytes-(address-a.base*4ull)) return &a;
  return nullptr;
}
std::string quote(const std::string &s) {
  std::string out="\"";for(unsigned char c:s) {
    if(c=='"' || c=='\\') {out+='\\';out+=c;}
    else if(c<32) {const char *hex="0123456789abcdef";out+="\\u00";out+=hex[c>>4];out+=hex[c&15];}
    else out+=c;
  }return out+'"';
}
}
extern "C" void warp32RegisterKernel(const void *fn,const char *path,const char *script,const int *kinds,unsigned count,unsigned words,unsigned scratch,const char *directory,unsigned block_threads) {
  if(registered || !fn || count>8 || scratch>words || scratch%32 || words%32 || (block_threads!=32 && block_threads!=64)) {error(cudaErrorNotSupported);return;}
  for(unsigned i=0;i<count;++i)if(kinds[i]<0 || kinds[i]>3) {error(cudaErrorNotSupported);return;}
  registered_block_threads=block_threads;
  registered=fn;registered_module=path;registered_bridge=script;registered_count=count;registered_words=words;
  registered_directory=directory;
  for(unsigned i=0;i<count;++i)registered_kinds[i]=kinds[i];scratch_base=scratch;
}
extern "C" cudaError_t cudaMalloc(void **p,size_t bytes) {
  initialize();
  if(!p || !registered || !bytes || bytes%4 || bytes>scratch_base*4ull) return error(cudaErrorInvalidValue);
  uint32_t words=(bytes/4+31)&~31u;
  uint32_t base=32; // Reserve zero/null and a guard vector.
  while(base+words<=scratch_base) {
    bool overlap=false;
    for(auto &a:allocations) if(a.live && base<a.base+a.words && a.base<base+words) {base=a.base+a.words;overlap=true;break;}
    if(!overlap) {allocations.push_back({base,words,uint32_t(bytes),true});*p=reinterpret_cast<void *>(uintptr_t(base)*4);return error(cudaSuccess);}
  }
  *p=nullptr;return error(cudaErrorMemoryAllocation);
}
extern "C" cudaError_t cudaFree(void *p) {
  if(!p)return error(cudaSuccess);
  for(auto &a:allocations) if(a.live && reinterpret_cast<uintptr_t>(p)==a.base*4ull) {a.live=false;return error(cudaSuccess);}
  return error(cudaErrorInvalidValue);
}
extern "C" cudaError_t cudaMemcpy(void *dst,const void *src,size_t bytes,cudaMemcpyKind kind) {
  if(!bytes)return error(cudaSuccess);
  if(!dst || !src || bytes%4)return error(cudaErrorInvalidValue);
  auto d=reinterpret_cast<uintptr_t>(dst),s=reinterpret_cast<uintptr_t>(src);
  if(kind==cudaMemcpyHostToDevice && find(dst,bytes)) std::memcpy(reinterpret_cast<unsigned char *>(memory.data())+d,src,bytes);
  else if(kind==cudaMemcpyDeviceToHost && find(src,bytes)) std::memcpy(dst,reinterpret_cast<unsigned char *>(memory.data())+s,bytes);
  else if(kind==cudaMemcpyDeviceToDevice && find(dst,bytes) && find(src,bytes)) std::memmove(reinterpret_cast<unsigned char *>(memory.data())+d,reinterpret_cast<unsigned char *>(memory.data())+s,bytes);
  else if(kind==cudaMemcpyHostToHost) std::memmove(dst,src,bytes);
  else return error(cudaErrorInvalidValue);
  return error(cudaSuccess);
}
extern "C" cudaError_t cudaDeviceSynchronize() {return last_error;}
extern "C" cudaError_t cudaGetLastError() {auto e=last_error;last_error=cudaSuccess;return e;}
extern "C" const char *cudaGetErrorString(cudaError_t e) {
  switch(e) {case cudaSuccess:return "success";case cudaErrorInvalidValue:return "invalid value";
    case cudaErrorMemoryAllocation:return "device memory allocation failed";case cudaErrorInvalidConfiguration:return registered_block_threads==64 ? "one-dimensional grid with blockDim=64 required" : "one-dimensional grid with blockDim=32 required";
    case cudaErrorLaunchFailure:return "Warp32 RTL launch failed";default:return "unsupported CUDA subset operation";}
}
extern "C" cudaError_t cudaLaunchKernel(const void *fn,dim3 grid,dim3 block,void **args,size_t shared,cudaStream_t stream) {
  initialize();
  if(fn!=registered || !args) return error(cudaErrorInvalidValue);
  if(!grid.x || grid.x>32768 || grid.y!=1 || grid.z!=1 || block.x!=registered_block_threads || block.y!=1 || block.z!=1 || shared || stream)
    return error(cudaErrorInvalidConfiguration);
  std::vector<uint32_t> packed;
#ifdef WARP32_QEMU
  if(std::find(parameter_kinds.begin(),parameter_kinds.end(),3)!=parameter_kinds.end())return error(cudaErrorNotSupported);
  if((registered_words!=512 && registered_words!=1024) || scratch_base!=registered_words/2 || registered_block_threads!=32)
    return error(cudaErrorNotSupported);
  std::vector<unsigned char> writable(memory.size(),0);
  std::vector<int> roles(allocations.size(),-1);
  std::fill(writable.begin()+scratch_base,writable.end(),1);
#endif
  for(unsigned i=0;i<parameter_kinds.size();++i) {
    if(!args[i])return error(cudaErrorInvalidValue);
    if(parameter_kinds[i]) {
      const void *p;std::memcpy(&p,args[i],sizeof(p));auto addr=reinterpret_cast<uintptr_t>(p);
      if(addr>0xffffffffull || addr%4 || !find(p,0))return error(cudaErrorInvalidValue);
#ifdef WARP32_QEMU
      auto *allocation=find(p,0);auto index=size_t(allocation-allocations.data());
      if(roles[index]!=-1 && roles[index]!=parameter_kinds[i])return error(cudaErrorInvalidValue);
      roles[index]=parameter_kinds[i];
      if(parameter_kinds[i]==2)
        std::fill(writable.begin()+addr/4,writable.begin()+allocation->base+allocation->bytes/4,1);
#endif
      packed.push_back(uint32_t(addr));
    } else {uint32_t v;std::memcpy(&v,args[i],4);packed.push_back(v);}
  }
#ifdef WARP32_QEMU
  return error(warp32QemuLaunch(module.c_str(),memory,packed,grid.x,writable));
#else
  try {
    if(!launch_number) {
      std::filesystem::create_directories(runtime_directory);
      std::string pattern=runtime_directory+"/process-"+std::to_string(getpid())+"-XXXXXX";
      std::vector<char> name(pattern.begin(),pattern.end());name.push_back(0);
      if(!mkdtemp(name.data()))throw std::runtime_error("cannot create unique runtime instance");
      runtime_directory=name.data();
      if(const char *receipt=std::getenv("WARP32_RUNTIME_RECEIPT")) {
        std::ofstream record(receipt);
        if(!record)throw std::runtime_error("cannot write runtime receipt");
        record<<"{\"runtime_directory\":"<<quote(runtime_directory)<<"}\n";
      }
    }
    auto directory=std::filesystem::path(runtime_directory)/("launch-"+std::to_string(++launch_number));
    std::filesystem::create_directories(directory);
    auto initial=directory/"memory.hex";std::ofstream mem(initial);
    for(auto v:memory)mem<<std::hex<<std::setw(8)<<std::setfill('0')<<v<<'\n';mem.close();
    auto request=directory/"request.json";std::ofstream out(request);
    out<<"{\"module\":"<<quote(module)<<",\"memory_hex\":"<<quote(initial.string())<<",\"grid_dim\":"<<grid.x<<",\"block_dim\":"<<block.x<<",\"arguments\":[";
    for(unsigned i=0;i<packed.size();++i)out<<(i ? "," : "")<<packed[i];
    out<<"],\"allocations\":[";bool first=true;
    for(auto a:allocations)if(a.live) {
      out<<(first ? "" : ",")<<"{\"base_word\":"<<a.base<<",\"storage_words\":"<<a.words<<",\"size_bytes\":"<<a.bytes<<'}';first=false;
    }out<<"]}\n";out.close();
    pid_t pid=fork();
    if(pid==0) {execlp("python3","python3",bridge.c_str(),request.c_str(),nullptr);_exit(127);}
    int status=0;if(pid<0 || waitpid(pid,&status,0)<0 || !WIFEXITED(status) || WEXITSTATUS(status)!=0)return error(cudaErrorLaunchFailure);
    std::ifstream actual(directory/"rtl/actual.hex");std::vector<uint32_t> downloaded(memory.size());
    for(auto &v:downloaded)if(!(actual>>std::hex>>v))return error(cudaErrorLaunchFailure);
    std::string extra;if(actual>>extra)return error(cudaErrorLaunchFailure);
    memory=std::move(downloaded);return error(cudaSuccess);
  }catch(const std::exception &e) {std::cerr<<"Warp32 runtime: "<<e.what()<<'\n';return error(cudaErrorLaunchFailure);}
#endif
}
extern "C" unsigned __cudaPushCallConfiguration(dim3 g,dim3 b,size_t s,cudaStream_t t) {
  pending_grid=g;pending_block=b;pending_shared=s;pending_stream=t;pending=true;return 0;
}
extern "C" cudaError_t __cudaPopCallConfiguration(dim3 *g,dim3 *b,size_t *s,cudaStream_t *t) {
  if(!pending)return error(cudaErrorInvalidConfiguration);*g=pending_grid;*b=pending_block;*s=pending_shared;*t=pending_stream;pending=false;return cudaSuccess;
}
extern "C" cudaError_t cudaConfigureCall(dim3 g,dim3 b,size_t s,cudaStream_t t) {legacy_arguments.clear();legacy_layout.clear();return cudaError_t(__cudaPushCallConfiguration(g,b,s,t));}
extern "C" cudaError_t cudaSetupArgument(const void *value,size_t bytes,size_t offset) {
  if(!value || (bytes!=4 && bytes!=sizeof(void *)) || offset+bytes>128)return error(cudaErrorInvalidValue);
  legacy_arguments.resize(std::max(legacy_arguments.size(),offset+bytes));std::memcpy(legacy_arguments.data()+offset,value,bytes);
  legacy_layout.push_back({offset,bytes});return cudaSuccess;
}
extern "C" cudaError_t cudaLaunch(const void *fn) {
  if(legacy_layout.size()!=parameter_kinds.size())return error(cudaErrorInvalidValue);
  std::vector<void *> pointers;for(auto a:legacy_layout)pointers.push_back(legacy_arguments.data()+a.offset);
  pending=false;return cudaLaunchKernel(fn,pending_grid,pending_block,pointers.data(),pending_shared,pending_stream);
}
