// Unitless animation phase -> forward kinematics for a virtual benchtop arm.
// No motion commands, external input, hardware or image-frame transform.
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>

using Point = std::array<double,3>;
Point link(Point p,double yaw,double elevation,double length) {
    p[0]+=length*std::cos(yaw)*std::cos(elevation);
    p[1]+=length*std::sin(yaw)*std::cos(elevation);
    p[2]+=length*std::sin(elevation);
    return p;
}
int main() {
    std::cout << "frame,yaw,shoulder,elbow,ex,ey,ez,wx,wy,wz,x,y,z\n" << std::setprecision(12);
    for(int i=0;i<240;i++) {
        const double t=2*std::acos(-1.)*i/240.;
        const double yaw=.65*std::sin(t), shoulder=1.04+.22*std::cos(2*t), elbow=-1.52+.22*std::sin(2*t);
        Point e=link({0,0,45},yaw,shoulder,120);
        Point w=link(e,yaw,shoulder+elbow,105);
        Point tip={w[0],w[1],w[2]-27};
        std::cout << i << ',' << yaw << ',' << shoulder << ',' << elbow;
        for(auto point:{e,w,tip}) for(double d:point) std::cout << ',' << d;
        std::cout << '\n';
    }
}
