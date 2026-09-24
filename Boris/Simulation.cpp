#include "Pusher.hpp"
#include <cmath>
#include <iostream>
#include <fstream>

using namespace pusher;

int main(){
    const real_t dt = 0.1;
    real_t t = 0.0;
    const real_t tmax = 10000.0;
    const coord_t x0 = {0, 0, 0};
    const coord_t v0 = {10, 0, 0};
    const real_t q = -1;
    const real_t m = 1;
    const EB_t EB = {0.01, 0, 0, 0, 0, 0.1};

    coord_t v = v0;
    coord_t x = x0;

    std::ofstream outfile("trajectory.csv");
    outfile << "t,x0,x1,x2,v0,v1,v2" << std::endl;
    Pusher<real_t> pusher(dt, q, m, EB, x, v);
    while (t < tmax) {
        v = pusher.ParticlePush();
        real_t gm  = std::sqrt(NORM_SQR(v) + 1);
        x[0] += v[0] * dt / gm;
        x[1] += v[1] * dt / gm;
        x[2] += v[2] * dt / gm;
        t += dt;
        outfile << t << "," << x[0] << "," << x[1] << "," << x[2] << "," << v[0] << "," << v[1] << "," << v[2] << std::endl;
        // std::cout << "t: " << t << ", x: (" << x[0] << ", " << x[1] << ", " << x[2] << "), v: (" << v[0] << ", " << v[1] << ", " << v[2] << ")" << std::endl;
    }
    outfile.close();
    return 0;




}
