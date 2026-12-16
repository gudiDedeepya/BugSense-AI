#include <bits/stdc++.h>
using namespace std;
long long area(long long width, long long height) { return width * height; }
int main() {
  int n;
  cin >> n;
  long long total = 0;
  while (n--) {
    long long w, h;
    cin >> w >> h;
    total += area(w, h);
  }
  cout << total << '\n';
}
