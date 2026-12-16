#include <bits/stdc++.h>
using namespace std;
long long square(long long value) { return value * value; }
int main() {
  int n;
  cin >> n;
  long long answer = 0, value;
  while (n--) {
    cin >> value;
    answer += square(value);
  }
  cout << answer << '\n';
}
