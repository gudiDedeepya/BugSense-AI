#include <bits/stdc++.h>
using namespace std;
int main() {
  int n;
  cin >> n;
  long long answer = 0, w, h;
  for (int i = 0; i < n; ++i) {
    cin >> w >> h;
    answer += w * h;
  }
  cout << answer << '\n';
}
