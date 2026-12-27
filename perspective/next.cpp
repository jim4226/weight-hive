// Timed follow-up on the exact same frozen inputs. The archived benchmark
// is included to keep its scoring, prechecks, format and operations intact.
#define main archived_main
#include "bench.cpp"
#undef main

namespace {
bool needs_top_three(const Data& d,int g,const Scores& a,int j) {
    if (!needs<Cascade>(d,g,a,j)) return false;
    double scale=d.scale[g];
    int r=-1, t=-1;
    for (int i=0;i<K;++i) {
        scale=std::max(scale,std::abs(a[i]));
        if (i==j) continue;
        if (r==-1 || a[i]>a[r]) {t=r; r=i;}
        else if (t==-1 || a[i]>a[t]) t=i;
    }
    if (scale>std::numeric_limits<double>::max()/8) return true;
    const double guard=(64*(K+2)*std::numeric_limits<double>::epsilon())*scale;
    const double c=std::exp(a[r]-a[j]), u=std::exp(a[t]-a[j]);
    const Matrix& w=d.bank[g];
    for (int k=0;k<K;++k) {
        const double delta=a[j]-a[k];
        if (j==k || delta>d.leader[g][j][k]+guard) continue;
        const double tau=delta-guard;
        auto diff=[&](int i){return (w[i][k]-w[i][j])-tau;};
        double bound=diff(j)+c*diff(r);
        bound+=u*diff(t);
        if (!(bound<0)) return true;
        double positive=0;
        for (int i=0;i<K;++i) {
            if (i!=j && i!=r && i!=t) positive+=std::max(0.,diff(i));
        }
        bound+=u*positive;
        if (!(bound<0)) return true;
    }
    return false;
}

void top_three(const Data& d,Byte* output) {
    for (std::size_t i=0;i<d.raw.size();++i) {
        const auto g=d.ids[i];
        Scores a;
        for (int k=0;k<K;++k) a[k]=d.raw[i][k]+d.bias[g][k];
        const int j=winner(a);
        if (d.enabled[g] && needs_top_three(d,g,a,j))
            output[i]=Byte(128+specialist(a,d.bank[g],a[j]));
        else output[i]=Byte(j);
    }
}

void compare() {
#ifdef _WIN32
    if (_setmode(_fileno(stdin),_O_BINARY)==-1) throw std::runtime_error("binary mode");
#endif
    const auto shape=read_n<std::uint32_t>(2);
    const auto n=shape[0],m=shape[1];
    if (n==0 || n>100000 || m==0 || m>255) throw std::runtime_error("bad shape");
    const Data d{read_n<Scores>(n), read_n<Byte>(n), read_n<Scores>(m),read_n<Byte>(m),
                 read_n<Matrix>(m),read_n<Matrix>(m),read_n<Matrix>(m),
                 read_n<Scores>(m),read_n<double>(m)};
    const auto expected=read_n<Byte>(n*(MODES+1));
    if (std::cin.peek()!=EOF || *std::max_element(d.ids.begin(),d.ids.end())>=m ||
        *std::max_element(d.enabled.begin(),d.enabled.end())>1) throw std::runtime_error("bad input");
    check(d.raw);check(d.bias);check(d.bank);check(d.plain);check(d.leader);
    check(d.gap);check(d.scale);
    std::vector<Byte> predictions(n);
    using Fn=void (*)(const Data&,Byte*);
    constexpr Fn methods[]={evaluate<Table>,evaluate<Enabled>,evaluate<Cascade>,top_three};
    constexpr int reference[]={Table,Enabled,Cascade,MODES};
    constexpr int order[]={0,1,3,2};
    long long ns[4][PASSES]{};
    for (int rep=-2;rep<PASSES;++rep) {
        for (int turn:order) {
            const int mode=(turn+rep+4)%4;
            const auto start=Clock::now();
            methods[mode](d,predictions.data());
            const auto stop=Clock::now();
            if (!std::equal(predictions.begin(),predictions.end(),
                           expected.begin()+reference[mode]*n))
                throw std::runtime_error("prediction or invocation differs from reference");
            if (rep>=0) ns[mode][rep]=
                std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
        }
    }
    for (const auto& times:ns) {
        for (auto v:times) std::cout<<v<<' ';
        std::cout<<'\n';
    }
}
}

int main() {
    try { compare(); return 0; }
    catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
