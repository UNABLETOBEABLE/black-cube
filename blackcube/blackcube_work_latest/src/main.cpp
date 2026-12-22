#define GL_GLEXT_PROTOTYPES
#include <GLFW/glfw3.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>
#include <algorithm>
#include <random>
#include <filesystem>
#include <fstream>
#include <optional>
#include <cstdio>
#include <memory>
#include <cstring>
#include <cctype>
#include <ctime>
#include <string>
#include "font_atlas.h"

using Clock = std::chrono::steady_clock;
static std::atomic<bool> running{false};
static std::atomic<bool> cancelled{false};
static std::atomic<uint64_t> calculations{0};
static std::atomic<uint64_t> frames{0};
static std::atomic<uint64_t> microStutters{0};
static std::atomic<uint64_t> stutters{0};
static std::atomic<uint64_t> memoryBytes{0};
static std::atomic<uint64_t> memorySink{0};

// Simulated power spikes: a repeating cycle of light load followed by a sudden
// full CPU + RAM + multiplied GPU load.
static constexpr double SPIKE_PERIOD_S=3.0;
static constexpr double SPIKE_LENGTH_S=1.0;
static constexpr int SPIKE_GPU_PASSES=4;
static bool simulatePowerSpikes=false;
static std::atomic<bool> spikeLull{false};


struct UsageSample { double cpu=0.0, gpu=-1.0, cpuTemp=-1.0, gpuTemp=-1.0; };
static std::vector<UsageSample> usageHistory;
static double currentCpuUse=0.0, currentGpuUse=-1.0, currentCpuTemp=-1.0, currentGpuTemp=-1.0;
static double finalCpuScore=0.0, finalGpuScore=0.0, finalAvgFrameMs=0.0, finalSeconds=0.0;
static double finalCpuWatts=-1.0, finalGpuWatts=-1.0;
static double finalMemoryBandwidth=-1.0;
static double finalAvgCpuUse=-1.0, finalAvgGpuUse=-1.0, finalAvgCpuTemp=-1.0, finalAvgGpuTemp=-1.0;
static bool finalIncomplete=false;
static std::string benchmarkError;
static int finalResolutionWidth=1280, finalResolutionHeight=720;
static int selectedResolution=1;
static bool menuFullscreen=false;
static std::string finalCpuModel="N/A", finalGpuModel="N/A";
static std::string lastBenchmarkFilename;
static const int resolutionPresets[4][2]={{1280,720},{1920,1080},{2560,1440},{3840,2160}};
static std::string timestampNow() {
    const std::time_t now=std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm,&now);
#else
    localtime_r(&now,&tm);
#endif
    std::ostringstream out; out<<std::put_time(&tm,"%Y-%m-%d_%H-%M-%S"); return out.str();
}
static void saveBenchmarkText() {
    namespace fs=std::filesystem;
    std::error_code ec; fs::create_directories("benchmarks",ec);
    const std::string stamp=timestampNow();
    fs::path path=fs::path("benchmarks")/("Benchmark_"+stamp+".txt");
    for(int suffix=1; fs::exists(path,ec); ++suffix)
        path=fs::path("benchmarks")/("Benchmark_"+stamp+"_"+std::to_string(suffix)+".txt");
    std::ofstream out(path);
    if(!out) { std::cerr<<"Could not save benchmark report: "<<path<<"\n"; return; }
    out<<"BLACKCUBE BENCHMARK\n";
    out<<"Date/time: "<<stamp<<"\n";
    out<<"GPU: "<<finalGpuModel<<"\n";
    out<<"CPU: "<<finalCpuModel<<"\n";
    out<<"Resolution: "<<finalResolutionWidth<<" x "<<finalResolutionHeight<<"\n";
    out<<"Completed: "<<(finalIncomplete?"NO":"YES")<<"\n";
    out<<"Simulated power spikes: "<<(simulatePowerSpikes?"ON":"OFF")<<"\n";
    out<<std::fixed<<std::setprecision(2);
    out<<"CPU score: "<<finalCpuScore<<"\nGPU score (FPS): "<<finalGpuScore
       <<"\nMicrostutters: "<<microStutters.load()<<"\nStutters: "<<stutters.load()
       <<"\nAverage frame time (ms): "<<finalAvgFrameMs<<"\nElapsed seconds: "<<finalSeconds
       <<"\nAverage CPU usage (%): "<<finalAvgCpuUse<<"\nAverage GPU usage (%): "<<finalAvgGpuUse
       <<"\nAverage CPU temperature (C): "<<finalAvgCpuTemp<<"\nAverage GPU temperature (C): "<<finalAvgGpuTemp
       <<"\nCPU power (W): "<<finalCpuWatts<<"\nGPU power (W): "<<finalGpuWatts
       <<"\nRAM bandwidth (GB/s): "<<finalMemoryBandwidth<<"\n";
    lastBenchmarkFilename=path.filename().string();
}

static bool readCpuTicks(uint64_t& idle, uint64_t& total) {
    std::ifstream f("/proc/stat"); std::string label; uint64_t user=0,nice=0,system=0,idleTicks=0,iowait=0,irq=0,softirq=0,steal=0;
    if(!(f>>label>>user>>nice>>system>>idleTicks>>iowait>>irq>>softirq>>steal) || label!="cpu") return false;
    idle=idleTicks+iowait; total=user+nice+system+idleTicks+iowait+irq+softirq+steal; return true;
}

struct CpuTickSample { uint64_t idle=0, total=0; };
static std::vector<CpuTickSample> readPerCoreTicks() {
    std::ifstream f("/proc/stat");
    std::vector<CpuTickSample> samples;
    std::string line;
    while (std::getline(f,line)) {
        if (line.rfind("cpu",0)!=0 || line.size()<4 || !std::isdigit(static_cast<unsigned char>(line[3]))) continue;
        std::istringstream row(line);
        std::string label; uint64_t user=0,nice=0,system=0,idle=0,iowait=0,irq=0,softirq=0,steal=0;
        if (!(row>>label>>user>>nice>>system>>idle>>iowait>>irq>>softirq>>steal)) continue;
        CpuTickSample sample;
        sample.idle=idle+iowait;
        sample.total=user+nice+system+idle+iowait+irq+softirq+steal;
        samples.push_back(sample);
    }
    return samples;
}
static std::string readCpuModel() {
    std::ifstream f("/proc/cpuinfo"); std::string line;
    while (std::getline(f,line)) {
        const auto pos=line.find(':');
        if(pos==std::string::npos) continue;
        std::string key=line.substr(0,pos);
        if(key.find("model name")!=std::string::npos || key=="Hardware") {
            std::string value=line.substr(pos+1);
            const auto first=value.find_first_not_of(" \\t");
            if(first!=std::string::npos) value=value.substr(first);
            return value;
        }
    }
    return "N/A";
}
static std::string hudSafeText(const std::string& in) {
    std::string out; out.reserve(in.size());
    for(unsigned char c:in) if(c>=32 && c<127) out.push_back(static_cast<char>(c));
    return out;
}

static std::string readFirstLine(const std::filesystem::path& p) {
    std::ifstream f(p); std::string value; std::getline(f,value); return value;
}
static std::optional<std::filesystem::path> findGpuDevicePath() {
    namespace fs=std::filesystem; std::error_code ec; const fs::path root("/sys/class/drm");
    if(!fs::exists(root,ec)) return std::nullopt;
    for(const auto& e:fs::directory_iterator(root,fs::directory_options::skip_permission_denied,ec)) {
        const auto n=e.path().filename().string();
        if(n.rfind("card",0)==0 && n.size()>4 && std::isdigit(static_cast<unsigned char>(n[4]))) {
            auto d=e.path()/"device"; if(fs::exists(d,ec)) return d;
        }
    } return std::nullopt;
}
static std::optional<std::filesystem::path> findGpuBusySensor() {
    namespace fs=std::filesystem; std::error_code ec; const fs::path root("/sys/class/drm");
    if(!fs::exists(root,ec)) return std::nullopt;
    for(const auto& e:fs::directory_iterator(root,fs::directory_options::skip_permission_denied,ec)) {
        auto p=e.path()/"device/gpu_busy_percent"; if(fs::exists(p,ec)) return p;
    } return std::nullopt;
}
static double readPercent(const std::filesystem::path& p) { double v=-1; std::ifstream f(p); if(f>>v) return std::clamp(v,0.0,100.0); return -1; }
static double readTemperatureC(const std::filesystem::path& p) {
    double milli=-1.0; std::ifstream f(p); if(!(f>>milli) || milli< -100000.0 || milli>250000.0) return -1.0;
    return milli/1000.0;
}
static std::optional<std::filesystem::path> findTemperatureSensor(bool gpu) {
    namespace fs=std::filesystem; std::error_code ec; const fs::path root("/sys/class/hwmon");
    if(!fs::exists(root,ec)) return std::nullopt;
    std::optional<fs::path> fallback;
    for(const auto& h:fs::directory_iterator(root,fs::directory_options::skip_permission_denied,ec)) {
        std::string name; { std::ifstream nf(h.path()/"name"); nf>>name; }
        for(int i=1;i<=20;i++) {
            fs::path input=h.path()/("temp"+std::to_string(i)+"_input");
            if(!fs::exists(input,ec)) continue;
            std::string label; { std::ifstream lf(h.path()/("temp"+std::to_string(i)+"_label")); std::getline(lf,label); }
            std::string id=name+" "+label;
            std::transform(id.begin(),id.end(),id.begin(),[](unsigned char c){return static_cast<char>(std::tolower(c));});
            if(gpu && (id.find("amdgpu")!=std::string::npos || id.find("radeon")!=std::string::npos)) return input;
            if(!gpu && (id.find("k10temp")!=std::string::npos || id.find("coretemp")!=std::string::npos || id.find("cpu")!=std::string::npos || id.find("package")!=std::string::npos)) {
                if(id.find("package")!=std::string::npos || id.find("tctl")!=std::string::npos || id.find("tdie")!=std::string::npos) return input;
                if(!fallback) fallback=input;
            }
            if(!fallback && !gpu) fallback=input;
        }
    }
    return fallback;
}

static const char* VS = R"GLSL(
#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 color;
uniform mat4 mvp;
out vec3 vColor;
out vec3 vPosition;
void main(){ gl_Position=mvp*vec4(position,1.0); vColor=color; vPosition=position; }
)GLSL";
static const char* FS = R"GLSL(
#version 330 core
in vec3 vColor;
out vec4 fragColor;
void main(){ fragColor = vec4(vColor, 1.0); }
)GLSL";

struct V { float x,y,z,r,g,b; };
// HUD/menu vertex. u < 0 means a solid shape, otherwise a font atlas lookup.
struct H { float x,y,z,r,g,b; float u=-1.0f, v=-1.0f; };
static constexpr int GRID=100;
static constexpr int SQUARES_PER_FACE=GRID*GRID;
static constexpr int VERTICES_PER_SQUARE=30; // top + four exposed side walls
static constexpr std::size_t VERTICES_PER_FACE=static_cast<std::size_t>(SQUARES_PER_FACE)*VERTICES_PER_SQUARE;

static GLuint compileShader(GLenum type, const char* src) {
    GLuint s=glCreateShader(type); glShaderSource(s,1,&src,nullptr); glCompileShader(s);
    GLint ok=0; glGetShaderiv(s,GL_COMPILE_STATUS,&ok);
    if(!ok){ char log[2048]; glGetShaderInfoLog(s,sizeof(log),nullptr,log); std::cerr<<"Shader error: "<<log<<"\n"; }
    return s;
}
static GLuint makeProgram() {
    GLuint a=compileShader(GL_VERTEX_SHADER,VS), b=compileShader(GL_FRAGMENT_SHADER,FS);
    GLuint p=glCreateProgram(); glAttachShader(p,a); glAttachShader(p,b); glLinkProgram(p);
    glDeleteShader(a); glDeleteShader(b);
    GLint ok=0; glGetProgramiv(p,GL_LINK_STATUS,&ok);
    if(!ok){ char log[2048]; glGetProgramInfoLog(p,sizeof(log),nullptr,log); std::cerr<<"Link error: "<<log<<"\n"; }
    return p;
}

static const char* HUD_VS = R"GLSL(
#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 color;
layout(location=2) in vec2 uv;
out vec3 vColor;
out vec2 vUv;
void main(){ gl_Position=vec4(position,1.0); vColor=color; vUv=uv; }
)GLSL";
static const char* HUD_FS = R"GLSL(
#version 330 core
in vec3 vColor;
in vec2 vUv;
uniform sampler2D font;
out vec4 fragColor;
void main(){
    float coverage=texture(font,vUv).r;
    fragColor=vec4(vColor, vUv.x<0.0 ? 1.0 : coverage);
}
)GLSL";

struct Hud {
    GLuint program=0, vao=0, vbo=0, texture=0;
    void create() {
        GLuint a=compileShader(GL_VERTEX_SHADER,HUD_VS), b=compileShader(GL_FRAGMENT_SHADER,HUD_FS);
        program=glCreateProgram(); glAttachShader(program,a); glAttachShader(program,b); glLinkProgram(program);
        glDeleteShader(a); glDeleteShader(b);
        glGenVertexArrays(1,&vao); glGenBuffers(1,&vbo);
        glBindVertexArray(vao); glBindBuffer(GL_ARRAY_BUFFER,vbo);
        glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,sizeof(H),(void*)0); glEnableVertexAttribArray(0);
        glVertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,sizeof(H),(void*)(3*sizeof(float))); glEnableVertexAttribArray(1);
        glVertexAttribPointer(2,2,GL_FLOAT,GL_FALSE,sizeof(H),(void*)(6*sizeof(float))); glEnableVertexAttribArray(2);
        glGenTextures(1,&texture); glBindTexture(GL_TEXTURE_2D,texture);
        glPixelStorei(GL_UNPACK_ALIGNMENT,1);
        glTexImage2D(GL_TEXTURE_2D,0,GL_R8,FONT_ATLAS_W,FONT_ATLAS_H,0,GL_RED,GL_UNSIGNED_BYTE,fontAtlas);
        glGenerateMipmap(GL_TEXTURE_2D);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
    }
    void draw(const std::vector<H>& vertices) const {
        glUseProgram(program);
        glBindTexture(GL_TEXTURE_2D,texture);
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
        glBindVertexArray(vao); glBindBuffer(GL_ARRAY_BUFFER,vbo);
        glBufferData(GL_ARRAY_BUFFER,static_cast<GLsizeiptr>(vertices.size()*sizeof(H)),vertices.data(),GL_DYNAMIC_DRAW);
        glDrawArrays(GL_TRIANGLES,0,static_cast<GLsizei>(vertices.size()));
        glDisable(GL_BLEND);
    }
    void destroy() {
        glDeleteBuffers(1,&vbo); glDeleteVertexArrays(1,&vao); glDeleteTextures(1,&texture); glDeleteProgram(program);
    }
};

static V pointOnFace(int axis, float sign, float u, float v, float height,
                     float r,float g,float b) {
    V q{}; q.r=r; q.g=g; q.b=b;
    if(axis==0){ q.x=sign*(1.0f+height); q.y=u; q.z=v; }
    if(axis==1){ q.x=u; q.y=sign*(1.0f+height); q.z=v; }
    if(axis==2){ q.x=u; q.y=v; q.z=sign*(1.0f+height); }
    return q;
}
static V pointAtBase(int axis, float sign, float u, float v,
                     float r,float g,float b) {
    return pointOnFace(axis,sign,u,v,0.0f,r,g,b);
}
static void addQuad(std::vector<V>& out, V a,V b,V c,V d) {
    out.insert(out.end(),{a,b,c,a,c,d});
}

static void hsvToRgb(float h, float s, float v, float& r, float& g, float& b);

// Each grid cell is an individually coloured raised tile with its own height.
static void buildFace(std::vector<V>& out, int face, std::mt19937& rng) {
    const int axis=face/2;
    const float sign=(face%2==0)?1.0f:-1.0f;
    std::uniform_real_distribution<float> hue(0.0f,360.0f);
    std::uniform_real_distribution<float> saturation(0.72f,1.0f);
    std::uniform_real_distribution<float> value(0.72f,1.0f);
    std::uniform_real_distribution<float> height(0.015f,0.24f);
    const std::size_t start=out.size();
    out.reserve(out.size()+VERTICES_PER_FACE);
    for(int y=0;y<GRID;y++) for(int x=0;x<GRID;x++) {
        const float u0=-1.0f+2.0f*x/GRID, u1=-1.0f+2.0f*(x+1)/GRID;
        const float v0=-1.0f+2.0f*y/GRID, v1=-1.0f+2.0f*(y+1)/GRID;
        const float h=height(rng);
        float r=0.0f,g=0.0f,b=0.0f;
        hsvToRgb(hue(rng), saturation(rng), value(rng), r, g, b);
        V a=pointOnFace(axis,sign,u0,v0,h,r,g,b);
        V bb=pointOnFace(axis,sign,u1,v0,h,r,g,b);
        V c=pointOnFace(axis,sign,u1,v1,h,r,g,b);
        V d=pointOnFace(axis,sign,u0,v1,h,r,g,b);
        V A=pointAtBase(axis,sign,u0,v0,r,g,b);
        V B=pointAtBase(axis,sign,u1,v0,r,g,b);
        V C=pointAtBase(axis,sign,u1,v1,r,g,b);
        V D=pointAtBase(axis,sign,u0,v1,r,g,b);
        addQuad(out,a,bb,c,d);       // raised top
        addQuad(out,A,B,bb,a);       // lower edge
        addQuad(out,B,C,c,bb);       // right edge
        addQuad(out,C,D,d,c);        // upper edge
        addQuad(out,D,A,a,d);        // left edge
    }
    // Defensive check: every face must occupy a fixed-size contiguous range.
    if(out.size()-start != VERTICES_PER_FACE) std::cerr<<"Internal tile mesh size error.\n";
}
static std::vector<V> makeCube(std::mt19937& rng) {
    std::vector<V> mesh;
    mesh.reserve(6*VERTICES_PER_FACE);
    for(int face=0;face<6;face++) buildFace(mesh,face,rng);
    return mesh;
}

static void cpuWorker() {
    volatile double sink=0.0;
    uint64_t local=0;
    while(running.load(std::memory_order_relaxed) && !cancelled.load()) {
        if(spikeLull.load(std::memory_order_relaxed)) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
        for(int i=1;i<=20000;i++) {
            double x=static_cast<double>((i+local)%100003)+0.123;
            sink += std::sin(x)*std::cos(x*0.5)+std::sqrt(x);
        }
        local += 20000;
        calculations.fetch_add(20000,std::memory_order_relaxed);
    }
    (void)sink;
}

// Streaming RAM workload: repeatedly copy a working set larger than typical caches.
static void memoryWorker() {
    constexpr std::size_t bytes = 16u * 1024u * 1024u;
    std::vector<unsigned char> source(bytes), destination(bytes);
    for(std::size_t i=0;i<bytes;i++) source[i]=static_cast<unsigned char>((i*131u+17u)&0xffu);
    uint64_t checksum=0;
    while(running.load(std::memory_order_relaxed) && !cancelled.load()) {
        if(spikeLull.load(std::memory_order_relaxed)) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
        std::memcpy(destination.data(),source.data(),bytes);
        checksum += destination[(checksum*997u)%bytes];
        memoryBytes.fetch_add(static_cast<uint64_t>(bytes)*2u,std::memory_order_relaxed);
    }
    memorySink.fetch_xor(checksum,std::memory_order_relaxed);
}

static std::optional<std::filesystem::path> findCpuEnergySensor() {
    namespace fs = std::filesystem;
    const fs::path root("/sys/class/powercap");
    std::error_code ec;
    if (!fs::exists(root, ec)) return std::nullopt;
    for (fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end; it != end; it.increment(ec)) {
        if (ec) { ec.clear(); continue; }
        if (it->path().filename() == "energy_uj") {
            const std::string path = it->path().string();
            if (path.find("intel-rapl") != std::string::npos || path.find("amd-rapl") != std::string::npos)
                return it->path();
        }
    }
    return std::nullopt;
}
static std::optional<std::filesystem::path> findGpuPowerSensor() {
    namespace fs = std::filesystem;
    const fs::path root("/sys/class/hwmon");
    std::error_code ec;
    if (!fs::exists(root, ec)) return std::nullopt;
    for (const auto& hw : fs::directory_iterator(root, fs::directory_options::skip_permission_denied, ec)) {
        std::ifstream nameFile(hw.path() / "name");
        std::string name; nameFile >> name;
        if (name != "amdgpu" && name.find("nvidia") == std::string::npos) continue;
        for (const char* candidate : {"power1_average", "power1_input"}) {
            fs::path sensor = hw.path() / candidate;
            if (fs::exists(sensor, ec)) return sensor;
        }
    }
    return std::nullopt;
}
static bool readIntFile(const std::filesystem::path& path, uint64_t& value) {
    std::ifstream file(path);
    return static_cast<bool>(file >> value);
}
static void hsvToRgb(float h, float s, float v, float& r, float& g, float& b) {
    const float c=v*s, x=c*(1.0f-std::fabs(std::fmod(h/60.0f,2.0f)-1.0f)), m=v-c;
    float rr=0,gg=0,bb=0;
    if(h<60){rr=c;gg=x;} else if(h<120){rr=x;gg=c;} else if(h<180){gg=c;bb=x;}
    else if(h<240){gg=x;bb=c;} else if(h<300){rr=x;bb=c;} else {rr=c;bb=x;}
    r=rr+m; g=gg+m; b=bb+m;
}

// Width in HUD units of a string drawn at the given scale (monospace).
static float textWidth(const std::string& text, float scale) {
    return static_cast<float>(text.size())*6.0f*std::max(scale,1.6f);
}
// (x, y) is the top-left of the capital letters; capitals are 7*scale tall.
static void appendHudText(std::vector<H>& out, const std::string& text, float x, float y,
                          float scale, int width, int height, float cr=1.0f, float cg=1.0f, float cb=1.0f,
                          float minScale=1.6f) {
    scale=std::max(scale,minScale); // never draw text too small to read
    const float texel=7.0f*scale/FONT_CAP_HEIGHT;
    const float w=FONT_CELL_W*texel, h=FONT_CELL_H*texel;
    for(unsigned char ch : text) {
        if(ch>32 && ch<127) {
            const int index=ch-32;
            const float u0=static_cast<float>((index%FONT_COLS)*FONT_CELL_W)/FONT_ATLAS_W;
            const float v0=static_cast<float>((index/FONT_COLS)*FONT_CELL_H)/FONT_ATLAS_H;
            const float u1=u0+static_cast<float>(FONT_CELL_W)/FONT_ATLAS_W;
            const float v1=v0+static_cast<float>(FONT_CELL_H)/FONT_ATLAS_H;
            const float left=x+3.0f*scale-w*0.5f, top=y-FONT_CAP_TOP*texel;
            const float x0=2.0f*left/width-1.0f, x1=2.0f*(left+w)/width-1.0f;
            const float y0=1.0f-2.0f*top/height, y1=1.0f-2.0f*(top+h)/height;
            H a{x0,y0,0,cr,cg,cb,u0,v0}, b{x1,y0,0,cr,cg,cb,u1,v0};
            H c{x1,y1,0,cr,cg,cb,u1,v1}, d{x0,y1,0,cr,cg,cb,u0,v1};
            out.insert(out.end(), {a,b,c,a,c,d});
        }
        x += 6.0f*scale;
    }
}

static void appendCircle(std::vector<H>& out, float cx, float cy, float radius,
                         int width, int height, float r, float g, float b) {
    const float nx=2.0f*cx/width-1.0f, ny=1.0f-2.0f*cy/height;
    H center{nx,ny,0,r,g,b};
    for(int k=0;k<16;k++) {
        float a0=6.28318530718f*k/16.0f, a1=6.28318530718f*(k+1)/16.0f;
        H a{nx+2.0f*radius*std::cos(a0)/width,ny-2.0f*radius*std::sin(a0)/height,0,r,g,b};
        H bb{nx+2.0f*radius*std::cos(a1)/width,ny-2.0f*radius*std::sin(a1)/height,0,r,g,b};
        out.push_back(center); out.push_back(a); out.push_back(bb);
    }
}

static void appendRect(std::vector<H>& out, float x, float y, float w, float h,
                       int width, int height, float r, float g, float b) {
    const float x0=2.0f*x/width-1.0f, x1=2.0f*(x+w)/width-1.0f;
    const float y0=1.0f-2.0f*y/height, y1=1.0f-2.0f*(y+h)/height;
    H a{x0,y0,0,r,g,b}, bb{x1,y0,0,r,g,b}, c{x1,y1,0,r,g,b}, d{x0,y1,0,r,g,b};
    out.insert(out.end(),{a,bb,c,a,c,d});
}

static void showPreviousBenchmarks() {
    if(!glfwInit()) return;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* w=glfwCreateWindow(1100,760,"BlackCube | Previous Benchmarks",nullptr,nullptr);
    if(!w){glfwTerminate();return;} glfwMakeContextCurrent(w); glfwSwapInterval(1);
    Hud hud; hud.create();
    std::vector<std::string> reports;
    std::error_code ec;
    if(std::filesystem::exists("benchmarks",ec))
        for(const auto& entry:std::filesystem::directory_iterator("benchmarks",ec))
            if(entry.is_regular_file() && entry.path().extension()==".txt") reports.push_back(entry.path().filename().string());
    std::sort(reports.rbegin(),reports.rend());
    while(!glfwWindowShouldClose(w)) {
        glfwPollEvents(); int width,height; glfwGetFramebufferSize(w,&width,&height);
        glViewport(0,0,width,height); glClearColor(0.055f,0.075f,0.13f,1); glClear(GL_COLOR_BUFFER_BIT);
        const float uiScale=std::max(0.5f,std::min(width/1100.0f,height/760.0f));
        width=static_cast<int>(width/uiScale); height=static_cast<int>(height/uiScale);
        std::vector<H> ui; appendHudText(ui,"Previous Benchmarks",35,30,3.0f,width,height,0.94f,0.96f,1.0f);
        appendHudText(ui,"Reports are saved in the benchmarks folder",35,75,1.7f,width,height,0.65f,0.75f,0.90f);
        if(reports.empty()) appendHudText(ui,"No benchmark reports yet",35,135,2.0f,width,height,0.86f,0.90f,0.98f);
        for(std::size_t i=0;i<reports.size() && i<14;i++)
            appendHudText(ui,hudSafeText(reports[i]),35,130.0f+static_cast<float>(i)*38.0f,1.8f,width,height,0.86f,0.90f,0.98f);
        appendHudText(ui,"Press Esc to return",35,height-55.0f,1.8f,width,height,0.35f,0.65f,1.0f);
        hud.draw(ui); glfwSwapBuffers(w);
        if(glfwGetKey(w,GLFW_KEY_ESCAPE)==GLFW_PRESS) break;
    }
    hud.destroy(); glfwDestroyWindow(w); glfwTerminate();
}

static void showScoreScreen();

static int runBenchmark(bool endless) {

    if(!glfwInit()){ std::cerr<<"GLFW initialization failed. Check your graphics drivers.\n"; return 1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* w=glfwCreateWindow(resolutionPresets[selectedResolution][0],resolutionPresets[selectedResolution][1],"BlackCube Benchmark | Starting",nullptr,nullptr);
    if(!w){ std::cerr<<"Could not create an OpenGL 3.3 window.\n"; glfwTerminate(); return 1; }
    if(menuFullscreen) {
        GLFWmonitor* monitor=glfwGetPrimaryMonitor();
        const GLFWvidmode* mode=monitor?glfwGetVideoMode(monitor):nullptr;
        if(monitor&&mode) glfwSetWindowMonitor(w,monitor,0,0,mode->width,mode->height,mode->refreshRate);
    }
    glfwMakeContextCurrent(w); glfwSwapInterval(0);
    glfwSetInputMode(w,GLFW_STICKY_KEYS,GLFW_TRUE);
    GLuint program=makeProgram();
    std::mt19937 shadeRng(std::random_device{}());
    auto mesh=makeCube(shadeRng);
    GLuint vao=0,vbo=0; glGenVertexArrays(1,&vao); glGenBuffers(1,&vbo);
    Hud hudRenderer; hudRenderer.create();
    glBindVertexArray(vao); glBindBuffer(GL_ARRAY_BUFFER,vbo);
    glBufferData(GL_ARRAY_BUFFER,mesh.size()*sizeof(V),mesh.data(),GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,sizeof(V),(void*)0); glEnableVertexAttribArray(0);
    glVertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,sizeof(V),(void*)(3*sizeof(float))); glEnableVertexAttribArray(1);
    glEnable(GL_DEPTH_TEST); glClearColor(0,0,0,1);

    calculations=0; frames=0; microStutters=0; stutters=0; memoryBytes=0; memorySink=0; cancelled=false; running=true;
    // Saturate all logical CPUs, not just one core. Keep the workers separate
    // from the render thread so the benchmark window remains responsive.
    unsigned int workerCount = std::thread::hardware_concurrency();
    if(workerCount == 0) workerCount = 1;
    spikeLull=simulatePowerSpikes;
    bool inSpike=false;
    int settleFrames=0;
    std::vector<std::thread> cpuWorkers;
    cpuWorkers.reserve(workerCount+1);
    for(unsigned int i=0; i<workerCount; ++i) cpuWorkers.emplace_back(cpuWorker);
    cpuWorkers.emplace_back(memoryWorker);
    auto start=Clock::now(), previousFrameStart=start, fpsWindowStart=start;
    uint64_t fpsWindowFrames=0;
    double displayedFps=0.0, lastFrameMs=0.0, totalFrameMs=0.0;
    std::vector<double> frameBracket; frameBracket.reserve(300);
    bool invalid=false;
    bool faceWasVisible[6]={false,false,false,false,false,false};
    const auto cpuEnergyPath = findCpuEnergySensor();
    const auto gpuPowerPath = findGpuPowerSensor();
    const auto gpuBusyPath = findGpuBusySensor();
    const auto gpuDevicePath = findGpuDevicePath();
    std::string gpuModel = gpuDevicePath ? readFirstLine(*gpuDevicePath/"product_name") : "N/A";
    if(gpuModel.empty() && gpuDevicePath) {
        const std::string vendor=readFirstLine(*gpuDevicePath/"vendor");
        const std::string device=readFirstLine(*gpuDevicePath/"device");
        gpuModel="GPU VENDOR "+(vendor.empty()?std::string("N/A"):vendor)+" DEVICE "+(device.empty()?std::string("N/A"):device);
    }
    finalGpuModel=gpuModel;
    const auto gpuVramTotalPath = gpuDevicePath ? std::optional<std::filesystem::path>(*gpuDevicePath/"mem_info_vram_total") : std::nullopt;
    const auto gpuVramUsedPath = gpuDevicePath ? std::optional<std::filesystem::path>(*gpuDevicePath/"mem_info_vram_used") : std::nullopt;
    const auto gpuResetPath = gpuDevicePath ? std::optional<std::filesystem::path>(*gpuDevicePath/"gpu_reset_count") : std::nullopt;
    uint64_t previousGpuResetCount=0;
    const bool haveGpuResetCount = gpuResetPath && readIntFile(*gpuResetPath,previousGpuResetCount);
    const auto cpuTempPath = findTemperatureSensor(false);
    const auto gpuTempPath = findTemperatureSensor(true);
    usageHistory.clear(); uint64_t cpuIdlePrev=0,cpuTotalPrev=0; bool haveCpuTicks=readCpuTicks(cpuIdlePrev,cpuTotalPrev);
    const std::string cpuModel = readCpuModel();
    finalCpuModel=cpuModel;
    std::vector<CpuTickSample> previousCoreTicks = readPerCoreTicks();
    std::vector<double> perCoreUsage(previousCoreTicks.size(),0.0);
    std::vector<bool> perCoreError(previousCoreTicks.size(),false);
    bool gpuError=false;
    benchmarkError.clear();
    uint64_t previousCpuEnergy = 0;
    const bool haveCpuEnergy = cpuEnergyPath && readIntFile(*cpuEnergyPath, previousCpuEnergy);
    auto powerSampleTime = start;
    double cpuWatts = -1.0, gpuWatts = -1.0;
    auto finishBracket=[&]() {
        if(frameBracket.empty()) return;
        double sum=0.0; for(double ms:frameBracket) sum+=ms;
        const double avg=sum/static_cast<double>(frameBracket.size());
        uint64_t micro=0, severe=0;
        for(double ms:frameBracket) {
            if(ms > avg*5.0) ++severe;
            else if(ms > avg*1.5) ++micro;
        }
        microStutters.fetch_add(micro,std::memory_order_relaxed);
        stutters.fetch_add(severe,std::memory_order_relaxed);
        frameBracket.clear();
    };

    while(!glfwWindowShouldClose(w)) {
        glfwPollEvents();
        if(glfwWindowShouldClose(w)) { invalid=true; break; }
        bool input=false;
        for(int k=GLFW_KEY_SPACE;k<=GLFW_KEY_LAST;k++) if(glfwGetKey(w,k)==GLFW_PRESS) { input=true; break; }
        for(int b=GLFW_MOUSE_BUTTON_1;b<=GLFW_MOUSE_BUTTON_LAST;b++) if(glfwGetMouseButton(w,b)==GLFW_PRESS) input=true;
        if(input) { invalid=true; break; }

        const auto frameStart=Clock::now();
        const double elapsed=std::chrono::duration<double>(frameStart-start).count();
        if(!endless && elapsed>=120.0) break;
        const double dtMs=std::chrono::duration<double,std::milli>(frameStart-previousFrameStart).count();
        previousFrameStart=frameStart;
        lastFrameMs=std::max(0.0,dtMs);
        totalFrameMs+=lastFrameMs;
        if(simulatePowerSpikes) {
            const bool spikeNow=std::fmod(elapsed,SPIKE_PERIOD_S)>=SPIKE_PERIOD_S-SPIKE_LENGTH_S;
            if(spikeNow!=inSpike) {
                // Judge stutters within one load level, so the intentional
                // load step is not reported as a stutter.
                finishBracket(); settleFrames=3;
                inSpike=spikeNow; spikeLull=!spikeNow;
            }
        }
        if(settleFrames>0) --settleFrames;
        else frameBracket.push_back(lastFrameMs);
        if(frameBracket.size()==300) finishBracket();

        int width,height; glfwGetFramebufferSize(w,&width,&height);
        finalResolutionWidth=width; finalResolutionHeight=height;
        glViewport(0,0,width,height); glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
        const float t=static_cast<float>(elapsed);
        const float c=std::cos(t*0.75f), s=std::sin(t*0.75f);
        const float cy=std::cos(t*0.53f), sy=std::sin(t*0.53f);
        const float aspect=height>0?static_cast<float>(width)/static_cast<float>(height):1.0f;
        const float f=1.0f/std::tan(45.0f*3.14159265f/360.0f);
        float r[16]={cy,sy*s,-sy*c,0, 0,c,s,0, sy,-cy*s,cy*c,0, 0,0,0,1};
        const float faceNormalZ[6]={-sy*c,sy*c,s,-s,cy*c,-cy*c};
        for(int face=0;face<6;face++) {
            const bool visible=faceNormalZ[face]>0.015f;
            if(faceWasVisible[face] && !visible) {
                const std::size_t first=static_cast<std::size_t>(face)*VERTICES_PER_FACE;
                std::vector<V> regenerated; regenerated.reserve(VERTICES_PER_FACE);
                buildFace(regenerated,face,shadeRng);
                std::copy(regenerated.begin(),regenerated.end(),mesh.begin()+static_cast<std::ptrdiff_t>(first));
                glBindBuffer(GL_ARRAY_BUFFER,vbo);
                glBufferSubData(GL_ARRAY_BUFFER,static_cast<GLintptr>(first*sizeof(V)),
                                static_cast<GLsizeiptr>(VERTICES_PER_FACE*sizeof(V)),mesh.data()+first);
            }
            faceWasVisible[face]=visible;
        }
        float view[16]={1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,-4.0f,1};
        float modelView[16]={};
        for(int col=0;col<4;col++) for(int row=0;row<4;row++)
            for(int k=0;k<4;k++) modelView[col*4+row]+=view[k*4+row]*r[col*4+k];
        float proj[16]={};
        proj[0]=f/aspect; proj[5]=f; proj[10]=(100.0f+0.1f)/(0.1f-100.0f);
        proj[11]=-1.0f; proj[14]=(2.0f*100.0f*0.1f)/(0.1f-100.0f);
        float m[16]={};
        for(int col=0;col<4;col++) for(int row=0;row<4;row++)
            for(int k=0;k<4;k++) m[col*4+row]+=proj[k*4+row]*modelView[col*4+k];
        glUseProgram(program); GLint loc=glGetUniformLocation(program,"mvp"); glUniformMatrix4fv(loc,1,GL_FALSE,m);
        glBindVertexArray(vao); glDrawArrays(GL_TRIANGLES,0,static_cast<GLsizei>(mesh.size()));
        if(inSpike) for(int pass=1;pass<SPIKE_GPU_PASSES;++pass) { // same image, extra GPU work
            glClear(GL_DEPTH_BUFFER_BIT);
            glDrawArrays(GL_TRIANGLES,0,static_cast<GLsizei>(mesh.size()));
        }
        // Scale the HUD with the window so text stays readable at 1440p and 4K.
        const float uiScale=std::max(0.5f,std::min(width/1280.0f,height/720.0f));
        width=static_cast<int>(width/uiScale); height=static_cast<int>(height/uiScale);
        // Draw a compact in-window HUD so FPS and elapsed time remain visible during the run.
        std::ostringstream fpsText, timeText;
        fpsText << "FPS " << std::fixed << std::setprecision(0) << displayedFps;
        const int shownSeconds=static_cast<int>(elapsed);
        timeText << "Time " << std::setfill('0') << std::setw(2) << shownSeconds/60
                 << ":" << std::setw(2) << shownSeconds%60;
        std::vector<H> hud; hud.reserve(12000);
        appendRect(hud,10.0f,10.0f,430.0f,simulatePowerSpikes?202.0f:172.0f,width,height,0.025f,0.035f,0.060f);
        appendHudText(hud,fpsText.str(),22.0f,20.0f,3.0f,width,height);
        appendHudText(hud,timeText.str(),22.0f,48.0f,3.0f,width,height);
        auto hudMetric=[&](const char* label,double value,float x,float y,float r,float g,float b) {
            std::ostringstream q; q<<label<<" "; if(value>=0.0) q<<std::fixed<<std::setprecision(0)<<value; else q<<"N/A";
            appendHudText(hud,q.str(),x,y,2.5f,width,height,r,g,b);
        };
        hudMetric("CPU %",currentCpuUse,22.0f,78.0f,0.2f,0.9f,0.35f);
        hudMetric("GPU %",currentGpuUse,220.0f,78.0f,0.25f,0.55f,1.0f);
        hudMetric("CPU C",currentCpuTemp,22.0f,105.0f,0.95f,0.55f,0.15f);
        hudMetric("GPU C",currentGpuTemp,220.0f,105.0f,0.95f,0.35f,0.2f);
        const double liveBandwidth=elapsed>0.0?static_cast<double>(memoryBytes.load())/elapsed/1.0e9:-1.0;
        hudMetric("RAM GB/s",liveBandwidth,22.0f,132.0f,0.75f,0.75f,1.0f);
        appendHudText(hud,"CUDA core N/A",220.0f,134.0f,2.0f,width,height,0.75f,0.75f,1.0f);
        appendHudText(hud,"Tensor core N/A",22.0f,160.0f,2.0f,width,height,0.75f,0.75f,1.0f);
        appendHudText(hud,"RT core N/A",220.0f,160.0f,2.0f,width,height,0.75f,0.75f,1.0f);
        if(simulatePowerSpikes)
            appendHudText(hud,inSpike?"Power spike: FULL LOAD":"Power spike: waiting",22.0f,190.0f,2.2f,width,height,
                          1.0f,inSpike?0.35f:0.85f,inSpike?0.25f:0.85f);
        // Per-logical-CPU live monitor. A compact square grid adapts to the
        // available right-hand panel while preserving one tile per CPU thread.
        const float panelX=width*0.66f, panelW=width*0.32f;
        appendRect(hud,panelX-12.0f,18.0f,panelW,static_cast<float>(height)-36.0f,width,height,0.025f,0.035f,0.060f);
        appendHudText(hud,"CPU cores",panelX,28.0f,3.0f,width,height,0.90f,0.94f,1.0f);
        const std::string modelText=hudSafeText(cpuModel);
        appendHudText(hud,modelText.substr(0,static_cast<std::size_t>((panelW-20.0f)/10.2f)),panelX,62.0f,1.7f,width,height,0.62f,0.73f,0.88f);
        const int coreCount=static_cast<int>(perCoreUsage.size());
        const float gridTop=108.0f, gridBottom=std::max(150.0f,height*0.57f);
        const float availH=std::max(30.0f,gridBottom-gridTop);
        const int cols=std::max(1,static_cast<int>(std::ceil(std::sqrt(std::max(1,coreCount)*panelW/availH))));
        const int rows=std::max(1,(coreCount+cols-1)/cols);
        const float gap=8.0f;
        const float tile=std::clamp(std::min((panelW-gap*(cols+1))/cols,(availH-gap*(rows+1))/rows),10.0f,72.0f);
        const float usedW=cols*tile+(cols-1)*gap;
        const float originX=panelX+(panelW-usedW)*0.5f;
        for(int i=0;i<coreCount;++i) {
            const int col=i%cols, row=i/cols;
            const float x=originX+col*(tile+gap), y=gridTop+row*(tile+gap);
            const float pct=perCoreUsage[static_cast<std::size_t>(i)];
            float cr=1.0f,cg=0.12f,cb=0.08f;
            if(perCoreError[static_cast<std::size_t>(i)]) { cr=0.05f; cg=0.25f; cb=1.0f; }
            else if(pct>30.0 && pct<85.0) {
                const float blend=static_cast<float>((pct-30.0)/55.0);
                cr=1.0f-blend*0.82f; cg=0.12f+blend*0.72f; cb=0.08f;
            } else if(pct>=85.0) { cr=0.10f; cg=0.88f; cb=0.22f; }
            appendRect(hud,x,y,tile,tile,width,height,cr,cg,cb);
            const std::string coreLabel="C"+std::to_string(i);
            appendHudText(hud,coreLabel,x+3.0f,y+5.0f,std::min(2.0f,tile/27.0f),width,height,0.04f,0.05f,0.07f,1.0f);
            std::ostringstream usageLabel; usageLabel<<std::fixed<<std::setprecision(0)<<pct<<"%";
            appendHudText(hud,usageLabel.str(),x+3.0f,y+tile*0.55f,std::min(2.2f,tile/26.0f),width,height,0.04f,0.05f,0.07f,1.0f);
        }
        // GPU monitor: Linux DRM exposes aggregate GPU busy and, on supported
        // drivers, aggregate VRAM capacity/usage. Physical VRAM chiplet topology
        // is not standardized by DRM, so never fabricate per-chip readings.
        const float gpuPanelY=height*0.61f;
        appendHudText(hud,"GPU / VRAM",panelX,gpuPanelY,2.7f,width,height,0.35f,0.65f,1.0f);
        const std::string gpuLabel=hudSafeText(gpuModel.empty()?"GPU NAME N/A":gpuModel);
        appendHudText(hud,gpuLabel.substr(0,static_cast<std::size_t>((panelW-20.0f)/10.8f)),panelX,gpuPanelY+34.0f,1.8f,width,height,0.70f,0.80f,0.98f);
        uint64_t vramTotalBytes=0,vramUsedBytes=0;
        double vramPct=-1.0;
        if(gpuVramTotalPath && gpuVramUsedPath &&
           readIntFile(*gpuVramTotalPath,vramTotalBytes) && readIntFile(*gpuVramUsedPath,vramUsedBytes) && vramTotalBytes>0)
            vramPct=std::clamp(100.0*static_cast<double>(vramUsedBytes)/static_cast<double>(vramTotalBytes),0.0,100.0);
        const float gpuTile=std::max(58.0f,std::min(82.0f,panelW*0.23f));
        const float gpuTileX=panelX, gpuTileY=gpuPanelY+60.0f;
        float gr=0.12f,gg=0.45f,gb=1.0f;
        if(gpuError) { gr=0.05f; gg=0.25f; gb=1.0f; }
        appendRect(hud,gpuTileX,gpuTileY,gpuTile,gpuTile,width,height,gr,gg,gb);
        appendHudText(hud,"GPU",gpuTileX+8.0f,gpuTileY+9.0f,1.8f,width,height,0.02f,0.04f,0.08f);
        std::ostringstream gpuUsageLabel;
        if(currentGpuUse>=0.0) gpuUsageLabel<<std::fixed<<std::setprecision(0)<<currentGpuUse<<"%";
        else gpuUsageLabel<<"N/A";
        appendHudText(hud,gpuUsageLabel.str(),gpuTileX+8.0f,gpuTileY+gpuTile*0.55f,2.0f,width,height,0.02f,0.04f,0.08f);
        const float vramTileX=gpuTileX+gpuTile+14.0f;
        appendRect(hud,vramTileX,gpuTileY,gpuTile,gpuTile,width,height,0.12f,0.65f,0.42f);
        appendHudText(hud,"VRAM",vramTileX+7.0f,gpuTileY+9.0f,1.7f,width,height,0.02f,0.04f,0.08f);
        std::ostringstream vramUsageLabel;
        if(vramPct>=0.0) vramUsageLabel<<std::fixed<<std::setprecision(0)<<vramPct<<"%";
        else vramUsageLabel<<"N/A";
        appendHudText(hud,vramUsageLabel.str(),vramTileX+8.0f,gpuTileY+gpuTile*0.55f,2.0f,width,height,0.02f,0.04f,0.08f);
        std::ostringstream vramDetail;
        if(vramTotalBytes>0) vramDetail<<"VRAM "<<std::fixed<<std::setprecision(1)
            <<(static_cast<double>(vramUsedBytes)/1073741824.0)<<" / "
            <<(static_cast<double>(vramTotalBytes)/1073741824.0)<<" GB";
        else vramDetail<<"VRAM capacity N/A";
        appendHudText(hud,vramDetail.str(),panelX,gpuTileY+gpuTile+12.0f,1.8f,width,height,0.78f,0.84f,0.94f);
        appendHudText(hud,"Aggregate device VRAM",panelX,gpuTileY+gpuTile+36.0f,1.6f,width,height,0.68f,0.76f,0.90f);
        appendHudText(hud,"Chiplet map: not exposed",panelX,gpuTileY+gpuTile+58.0f,1.6f,width,height,0.68f,0.76f,0.90f);
        // Live CPU and GPU utilization history graph (0 to 100 percent).
        const float gx=28.0f, gy=height-132.0f, gw=(panelX-12.0f-28.0f-32.0f)*0.5f, gh=88.0f;
        appendRect(hud,gx,gy,gw,gh,width,height,0.035f,0.035f,0.035f);
        appendHudText(hud,"CPU",gx+8,gy+8,2.0f,width,height,0.2f,0.9f,0.35f);
        appendHudText(hud,"GPU",gx+100,gy+8,2.0f,width,height,0.25f,0.55f,1.0f);
        if(!usageHistory.empty()) {
            const float plotTop=gy+27.0f, plotH=gh-34.0f, colW=std::max(1.0f,(gw-16.0f)/usageHistory.size());
            for(std::size_t i=0;i<usageHistory.size();++i) {
                float x=gx+8.0f+i*colW;
                float ch=static_cast<float>(usageHistory[i].cpu/100.0*plotH);
                appendRect(hud,x,plotTop+plotH-ch,std::max(1.0f,colW*0.42f),ch,width,height,0.2f,0.9f,0.35f);
                if(usageHistory[i].gpu>=0.0) { float ghh=static_cast<float>(usageHistory[i].gpu/100.0*plotH);
                    appendRect(hud,x+colW*0.48f,plotTop+plotH-ghh,std::max(1.0f,colW*0.42f),ghh,width,height,0.25f,0.55f,1.0f); }
            }
        }
        // Temperature history graph, plotted in Celsius over a 30-110 C range.
        const float tx=gx+gw+16.0f, ty=gy, tw=gw, th=gh;
        appendRect(hud,tx,ty,tw,th,width,height,0.035f,0.035f,0.035f);
        appendHudText(hud,"Temp C: CPU/GPU",tx+8,ty+8,2.0f,width,height,0.95f,0.65f,0.25f);
        if(!usageHistory.empty()) {
            const float pt=ty+27.0f, ph=th-34.0f, cw=std::max(1.0f,(tw-16.0f)/usageHistory.size());
            for(std::size_t i=0;i<usageHistory.size();++i) {
                const float x=tx+8.0f+i*cw;
                if(usageHistory[i].cpuTemp>=0.0) { float h=static_cast<float>(std::clamp((usageHistory[i].cpuTemp-30.0)/80.0,0.0,1.0)*ph); appendRect(hud,x,pt+ph-h,std::max(1.0f,cw*0.42f),h,width,height,0.95f,0.65f,0.2f); }
                if(usageHistory[i].gpuTemp>=0.0) { float h=static_cast<float>(std::clamp((usageHistory[i].gpuTemp-30.0)/80.0,0.0,1.0)*ph); appendRect(hud,x+cw*0.48f,pt+ph-h,std::max(1.0f,cw*0.42f),h,width,height,0.95f,0.25f,0.2f); }
            }
        }
        glDisable(GL_DEPTH_TEST);
        hudRenderer.draw(hud);
        const GLenum renderError=glGetError();
        if(renderError!=GL_NO_ERROR) {
            gpuError=true;
            if(benchmarkError.empty()) {
                std::ostringstream e; e<<"GPU OPENGL ERROR 0X"<<std::hex<<renderError;
                benchmarkError=e.str();
            }
        }
        glEnable(GL_DEPTH_TEST);
        glfwSwapBuffers(w);
        if(!benchmarkError.empty()) { invalid=true; break; }
        const auto frameEnd=Clock::now();
        frames.fetch_add(1); fpsWindowFrames++;
        const auto fpsNow=frameEnd;
        const double fpsWindowSeconds=std::chrono::duration<double>(fpsNow-fpsWindowStart).count();
        if (std::chrono::duration<double>(fpsNow-powerSampleTime).count() >= 0.5) {
            const double sampleSeconds = std::chrono::duration<double>(fpsNow-powerSampleTime).count();
            if (haveCpuEnergy) {
                uint64_t currentEnergy = 0;
                if (readIntFile(*cpuEnergyPath, currentEnergy) && currentEnergy >= previousCpuEnergy)
                    cpuWatts = static_cast<double>(currentEnergy - previousCpuEnergy) / 1000000.0 / sampleSeconds;
                previousCpuEnergy = currentEnergy;
            }
            if (gpuPowerPath) {
                uint64_t microwatts = 0;
                if (readIntFile(*gpuPowerPath, microwatts)) gpuWatts = static_cast<double>(microwatts) / 1000000.0;
            }
            uint64_t idleNow=0,totalNow=0; double cpuUse=0.0;
            if(haveCpuTicks && readCpuTicks(idleNow,totalNow) && totalNow>cpuTotalPrev) {
                cpuUse=100.0*static_cast<double>((totalNow-cpuTotalPrev)-(idleNow-cpuIdlePrev))/static_cast<double>(totalNow-cpuTotalPrev);
                cpuUse=std::clamp(cpuUse,0.0,100.0); cpuIdlePrev=idleNow; cpuTotalPrev=totalNow;
            } else if(readCpuTicks(cpuIdlePrev,cpuTotalPrev)) haveCpuTicks=true;
            double gpuUse=gpuBusyPath?readPercent(*gpuBusyPath):-1.0;
            const auto coreNow=readPerCoreTicks();
            if(coreNow.size()==previousCoreTicks.size()) {
                for(std::size_t i=0;i<coreNow.size();++i) {
                    if(coreNow[i].total<previousCoreTicks[i].total || coreNow[i].idle<previousCoreTicks[i].idle) {
                        perCoreError[i]=true;
                        if(benchmarkError.empty()) benchmarkError="CPU CORE "+std::to_string(i)+" REPORTED INVALID COUNTERS";
                    }
                    const uint64_t totalDelta=coreNow[i].total-previousCoreTicks[i].total;
                    const uint64_t idleDelta=coreNow[i].idle-previousCoreTicks[i].idle;
                    if(totalDelta>0) perCoreUsage[i]=std::clamp(100.0*static_cast<double>(totalDelta-idleDelta)/static_cast<double>(totalDelta),0.0,100.0);
                }
            }
            previousCoreTicks=coreNow;
            if(haveGpuResetCount) {
                uint64_t resetNow=previousGpuResetCount;
                if(readIntFile(*gpuResetPath,resetNow) && resetNow>previousGpuResetCount) {
                    gpuError=true;
                    if(benchmarkError.empty()) benchmarkError="GPU RESET DETECTED";
                }
                previousGpuResetCount=resetNow;
            }
            currentCpuUse=cpuUse; currentGpuUse=gpuUse;
            currentCpuTemp=cpuTempPath?readTemperatureC(*cpuTempPath):-1.0;
            currentGpuTemp=gpuTempPath?readTemperatureC(*gpuTempPath):-1.0;
            usageHistory.push_back({cpuUse,gpuUse,currentCpuTemp,currentGpuTemp}); if(usageHistory.size()>180) usageHistory.erase(usageHistory.begin());
            powerSampleTime = fpsNow;
        }
        if(fpsWindowSeconds>=0.5) {
            displayedFps=static_cast<double>(fpsWindowFrames)/fpsWindowSeconds;
            const int totalSeconds=static_cast<int>(elapsed);
            std::ostringstream title;
            title<<"BlackCube | FPS "<<std::fixed<<std::setprecision(0)<<displayedFps
                 <<" | Frame "<<std::setprecision(0)<<lastFrameMs<<" ms"
                 <<" | Micro "<<microStutters.load()<<" | Stutter "<<stutters.load()
                 <<" | CPU "<<(cpuWatts>=0.0?([&](){std::ostringstream q;q<<std::fixed<<std::setprecision(0)<<cpuWatts;return q.str();})():std::string("N/A"))<<" W"
                 <<" | GPU "<<(gpuWatts>=0.0?([&](){std::ostringstream q;q<<std::fixed<<std::setprecision(0)<<gpuWatts;return q.str();})():std::string("N/A"))<<" W"
                 <<" | Time "<<std::setfill('0')<<std::setw(2)<<totalSeconds/60<<":"<<std::setw(2)<<totalSeconds%60;
            glfwSetWindowTitle(w,title.str().c_str());
            fpsWindowFrames=0; fpsWindowStart=fpsNow;
        }
    }
    if(!frameBracket.empty()) finishBracket();
    const auto end=Clock::now();
    if(!endless && std::chrono::duration<double>(end-start).count()>=120.0) invalid=false;
    running=false;
    spikeLull=false;
    for(auto& worker : cpuWorkers) if(worker.joinable()) worker.join();
    const double seconds=std::chrono::duration<double>(end-start).count();
    const double avgMs=frames.load()>0?totalFrameMs/static_cast<double>(frames.load()):0.0;
    finalSeconds=seconds; finalAvgFrameMs=avgMs;
    finalCpuScore=seconds>0.0?(static_cast<double>(calculations.load())/seconds)/10000.0:0.0;
    finalGpuScore=seconds>0.0?static_cast<double>(frames.load())/seconds:0.0;
    finalCpuWatts=cpuWatts; finalGpuWatts=gpuWatts;
    finalMemoryBandwidth=seconds>0.0?static_cast<double>(memoryBytes.load())/seconds/1.0e9:-1.0;
    finalIncomplete=(!endless && (invalid || std::chrono::duration<double>(end-start).count()<120.0)) || !benchmarkError.empty();
    if(!benchmarkError.empty()) std::cerr<<"BENCHMARK ERROR: "<<benchmarkError<<" (blue monitor tile)\\n";
    auto averageField=[&](auto member) { double sum=0.0; std::size_t n=0; for(const auto& sample:usageHistory) { double v=sample.*member; if(v>=0.0) { sum+=v; ++n; } } return n?sum/static_cast<double>(n):-1.0; };
    finalAvgCpuUse=averageField(&UsageSample::cpu); finalAvgGpuUse=averageField(&UsageSample::gpu);
    finalAvgCpuTemp=averageField(&UsageSample::cpuTemp); finalAvgGpuTemp=averageField(&UsageSample::gpuTemp);
    glDeleteBuffers(1,&vbo); glDeleteVertexArrays(1,&vao);
    hudRenderer.destroy(); glDeleteProgram(program);
    glfwDestroyWindow(w); glfwTerminate();
    if(invalid && !endless) std::cout<<"\nBENCHMARK NOT COMPLETED: interrupted before the 2-minute run finished.\n";
    saveBenchmarkText();
    showScoreScreen();
    return 0;
}


static void showScoreScreen() {
    if(!glfwInit()) return;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* w=glfwCreateWindow(1000,780,"BlackCube | Benchmark Results",nullptr,nullptr);
    if(!w){glfwTerminate();return;} glfwMakeContextCurrent(w); glfwSwapInterval(1);
    Hud hud; hud.create();
    while(!glfwWindowShouldClose(w)) {
        glfwPollEvents(); int width,height; glfwGetFramebufferSize(w,&width,&height);
        glViewport(0,0,width,height); glClearColor(0.055f,0.075f,0.13f,1); glClear(GL_COLOR_BUFFER_BIT);
        const float uiScale=std::max(0.5f,std::min(width/1000.0f,height/780.0f));
        width=static_cast<int>(width/uiScale); height=static_cast<int>(height/uiScale);
        std::vector<H> ui; float scale=2.6f;
        // Subtle blue-purple accent bands make the result page distinct from the old plain white screen.
        appendRect(ui,0,0,static_cast<float>(width),7,width,height,0.20f,0.48f,0.88f);
        appendHudText(ui,"BlackCube Results",45,25,4.0f,width,height,0.94f,0.96f,1.0f);
        if(finalIncomplete) appendHudText(ui,"Warning: benchmark not completed",45,78,2.8f,width,height,1.0f,0.35f,0.25f);
        if(!benchmarkError.empty()) appendHudText(ui,hudSafeText("Error: "+benchmarkError),45,105,1.8f,width,height,0.10f,0.35f,1.0f);
        auto line=[&](const std::string& label,double value,int y) { std::ostringstream q; q<<label<<" "; if(value>=0.0) q<<std::fixed<<std::setprecision(0)<<value; else q<<"N/A"; appendHudText(ui,q.str(),55,y,scale,width,height,0.86f,0.90f,0.98f); };
        line("CPU score",finalCpuScore,120); line("GPU score (FPS)",finalGpuScore,160);
        line("Microstutters",static_cast<double>(microStutters.load()),200); line("Stutters",static_cast<double>(stutters.load()),240);
        line("Avg frame time (ms)",finalAvgFrameMs,280); line("Elapsed seconds",finalSeconds,320);
        line("Avg CPU usage (%)",finalAvgCpuUse,360); line("Avg GPU usage (%)",finalAvgGpuUse,400);
        line("Avg CPU temp (C)",finalAvgCpuTemp,440); line("Avg GPU temp (C)",finalAvgGpuTemp,480);
        line("CPU watts",finalCpuWatts,520); line("GPU watts",finalGpuWatts,560);
        line("RAM bandwidth (GB/s)",finalMemoryBandwidth,600);
        appendHudText(ui,"CUDA core usage: N/A",55,640,2.3f,width,height,0.86f,0.90f,0.98f);
        appendHudText(ui,"Tensor core usage: N/A",55,675,2.3f,width,height,0.86f,0.90f,0.98f);
        appendHudText(ui,"RT core usage: N/A",55,710,2.3f,width,height,0.86f,0.90f,0.98f);
        appendHudText(ui,"Resolution",55,745,2.0f,width,height,0.65f,0.75f,0.90f);
        appendHudText(ui,std::to_string(finalResolutionWidth)+" x "+std::to_string(finalResolutionHeight),260,745,2.0f,width,height,0.65f,0.75f,0.90f);
        appendHudText(ui,std::string("Power spikes: ")+(simulatePowerSpikes?"On":"Off"),520,745,2.0f,width,height,0.65f,0.75f,0.90f);
        hud.draw(ui); glfwSwapBuffers(w);
    }
    hud.destroy(); glfwDestroyWindow(w); glfwTerminate();
}


int main() {
    if (!glfwInit()) { std::cerr << "GLFW initialization failed. Check your graphics drivers.\n"; return 1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* menu=glfwCreateWindow(1280,720,"BlackCube Benchmark",nullptr,nullptr);
    if (!menu) { std::cerr << "Could not create the application window.\n"; glfwTerminate(); return 1; }
    glfwMakeContextCurrent(menu); glfwSwapInterval(1);
    Hud hud; hud.create();
    glDisable(GL_DEPTH_TEST);
    int selected=0; bool wasDown=false, draggingSlider=false, showPreviousRequested=false;
    while (!glfwWindowShouldClose(menu) && selected==0) {
        glfwPollEvents();
        int ww=0,wh=0,fw=0,fh=0;
        glfwGetWindowSize(menu,&ww,&wh); glfwGetFramebufferSize(menu,&fw,&fh);
        glViewport(0,0,fw,fh); glClearColor(0.055f,0.075f,0.13f,1.0f); glClear(GL_COLOR_BUFFER_BIT);
        // Lay the menu out on a 1280x720-based canvas that scales with the window.
        const float uiScale=std::max(0.5f,std::min(ww/1280.0f,wh/720.0f));
        fw=static_cast<int>(ww/uiScale); fh=static_cast<int>(wh/uiScale);
        const float sx=1.0f, sy=1.0f;
        std::vector<H> ui;
        for(float yy=12.0f*sy; yy<fh; yy+=20.0f*sy) {
            const int row=static_cast<int>(yy/(20.0f*sy));
            const float offset=(row%2 ? 10.0f : 0.0f)*sx;
            for(float xx=12.0f*sx+offset; xx<fw; xx+=20.0f*sx)
                appendCircle(ui,xx,yy,1.35f*std::min(sx,sy),fw,fh,0.16f,0.22f,0.34f);
        }
        appendHudText(ui,"BlackCube Benchmark",fw*0.5f-textWidth("BlackCube Benchmark",4.0f)*0.5f,55.0f*sy,4.0f*sx,fw,fh,0.94f,0.96f,1.0f);
        const float buttonW=520.0f*sx, buttonH=68.0f*sy, gap=17.0f*sy;
        const float left=(fw-buttonW)*0.5f, top=145.0f*sy;
        const char* labels[3]={"2 Minute Benchmark","Endless Benchmark","Previous Benchmarks"};
        double mx=0,my=0; glfwGetCursorPos(menu,&mx,&my);
        const float px=static_cast<float>(mx)/uiScale, py=static_cast<float>(my)/uiScale;
        int hovered=-1;
        for(int i=0;i<3;i++) {
            float y=top+i*(buttonH+gap);
            bool inside=px>=left && px<=left+buttonW && py>=y && py<=y+buttonH;
            if(inside) hovered=i;
            float shade=inside?0.20f:0.11f;
            appendRect(ui,left,y,buttonW,buttonH,fw,fh,shade,shade+0.025f,shade+0.07f);
            if(inside) appendRect(ui,left,y,5.0f*sx,buttonH,fw,fh,0.25f,0.55f,0.95f);
            float textScale=2.35f*sx;
            float textW=static_cast<float>(std::char_traits<char>::length(labels[i]))*6.0f*textScale;
            appendHudText(ui,labels[i],(fw-textW)*0.5f,y+(buttonH-7.0f*textScale)*0.5f,textScale,fw,fh,1,1,1);
        }
        // Resolution slider: four supported display modes.
        const float sliderX=fw*0.22f, sliderY=top+3*(buttonH+gap)+42.0f*sy, sliderW=fw*0.56f;
        appendHudText(ui,"Display resolution",sliderX,sliderY-34.0f*sy,1.8f*sx,fw,fh,0.72f,0.82f,0.96f);
        appendRect(ui,sliderX,sliderY,sliderW,7.0f*sy,fw,fh,0.20f,0.27f,0.39f);
        for(int i=0;i<4;i++) {
            const float cx=sliderX+sliderW*static_cast<float>(i)/3.0f;
            appendCircle(ui,cx,sliderY+3.5f*sy, i==selectedResolution?10.0f*sy:6.0f*sy,fw,fh,
                         i==selectedResolution?0.25f:0.48f,i==selectedResolution?0.65f:0.55f,0.98f);
        }
        const std::string resText=std::to_string(resolutionPresets[selectedResolution][0])+" x "+std::to_string(resolutionPresets[selectedResolution][1]);
        appendHudText(ui,resText,fw*0.5f-textWidth(resText,1.8f)*0.5f,sliderY+23.0f*sy,1.8f*sx,fw,fh,0.88f,0.92f,1.0f);
        const float fullX=fw*0.5f-120.0f*sx, fullY=fh-72.0f*sy, fullW=240.0f*sx, fullH=44.0f*sy;
        const bool fullHover=px>=fullX&&px<=fullX+fullW&&py>=fullY&&py<=fullY+fullH;
        appendRect(ui,fullX,fullY,fullW,fullH,fw,fh,fullHover?0.20f:0.11f,0.14f,0.22f);
        appendHudText(ui,menuFullscreen?"Windowed":"Fullscreen",fullX+(fullW-textWidth(menuFullscreen?"Windowed":"Fullscreen",2.0f))*0.5f,fullY+15.0f*sy,2.0f*sx,fw,fh,1,1,1);
        // Checkbox: simulated power spikes (the label is clickable too).
        const std::string spikeText="Simulate power spikes";
        const float boxSize=28.0f, checkW=boxSize+14.0f+textWidth(spikeText,2.2f);
        const float checkX=(fw-checkW)*0.5f, checkY=sliderY+74.0f;
        const bool checkHover=px>=checkX-8&&px<=checkX+checkW+8&&py>=checkY-8&&py<=checkY+boxSize+8;
        appendRect(ui,checkX,checkY,boxSize,boxSize,fw,fh,checkHover?0.55f:0.40f,checkHover?0.75f:0.55f,0.98f);
        appendRect(ui,checkX+3,checkY+3,boxSize-6,boxSize-6,fw,fh,0.11f,0.14f,0.22f);
        if(simulatePowerSpikes) appendRect(ui,checkX+7,checkY+7,boxSize-14,boxSize-14,fw,fh,0.25f,0.65f,0.98f);
        appendHudText(ui,spikeText,checkX+boxSize+14.0f,checkY+6.0f,2.2f,fw,fh,1,1,1);
        hud.draw(ui);
        bool down=glfwGetMouseButton(menu,GLFW_MOUSE_BUTTON_LEFT)==GLFW_PRESS;
        const bool onSlider=px>=sliderX-12.0f*sx&&px<=sliderX+sliderW+12.0f*sx&&py>=sliderY-15.0f*sy&&py<=sliderY+18.0f*sy;
        if(down && onSlider) {
            draggingSlider=true;
            const float fraction=std::clamp((px-sliderX)/sliderW,0.0f,1.0f);
            selectedResolution=static_cast<int>(std::round(fraction*3.0f));
        }
        if(!down) draggingSlider=false;
        if(down && !wasDown && hovered>=0) {
            if(hovered==0) selected=1;
            else if(hovered==1) selected=2;
            else if(hovered==2) { showPreviousRequested=true; glfwSetWindowShouldClose(menu,GLFW_TRUE); }
        }
        if(down && !wasDown && checkHover) simulatePowerSpikes=!simulatePowerSpikes;
        if(down && !wasDown && fullHover) {
            menuFullscreen=!menuFullscreen;
            if(menuFullscreen) {
                GLFWmonitor* monitor=glfwGetPrimaryMonitor();
                const GLFWvidmode* mode=glfwGetVideoMode(monitor);
                if(monitor&&mode) glfwSetWindowMonitor(menu,monitor,0,0,mode->width,mode->height,mode->refreshRate);
            } else glfwSetWindowMonitor(menu,nullptr,80,80,1280,720,0);
        }
        wasDown=down;
        glfwSwapBuffers(menu);
    }
    const bool openedPrevious=showPreviousRequested;
    hud.destroy();
    glfwDestroyWindow(menu); glfwTerminate();
    if(openedPrevious) { showPreviousBenchmarks(); return main(); }
    if(selected==0) return 0;
    return runBenchmark(selected==2);
}
