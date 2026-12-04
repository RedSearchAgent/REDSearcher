import os
import requests
import time


proxy_url = os.getenv("PROXY_URL")
new_proxy_url1 = os.getenv("SECOND_PROXY_URL")

def test_local_ip():
    # 使用更稳定的API服务
    test_urls = [
        'https://api.ipify.org?format=json',  # 最稳定的选择
        'https://ipinfo.io/ip',  # 备选1
        'https://checkip.amazonaws.com',  # AWS服务，很稳定
        'http://httpbin.org/ip',  # 备选2
    ]
    
    for url in test_urls:
        try:
            response = requests.get(url, timeout=10)
            if 'ipify' in url:
                print(response.json()['ip'])
            elif 'ipinfo' in url or 'amazonaws' in url:
                print(response.text.strip())
            else:
                print(response.json()['origin'])
            return
        except Exception as e:
            continue
    print("所有测试URL都失败了")


def test_proxy_availability(proxy_url, test_url='https://api.ipify.org?format=json', timeout=10):
    """
    测试代理IP可用性
    :param proxy_url: 代理地址，如 'http://127.0.0.1:8080'
    :param test_url: 测试目标URL
    :param timeout: 超时时间（秒）
    :return: 成功返回响应时间，失败返回None
    """
    proxies = {
        'http': proxy_url,
        'https': proxy_url
    }
    try:
        start_time = time.time()
        response = requests.get(test_url, proxies=proxies, timeout=timeout)
        end_time = time.time()
        if response.status_code == 200:
            print(f"✓ 代理可用！响应时间: {end_time - start_time:.2f}秒")
            # 根据不同API格式解析IP
            try:
                if 'ipify' in test_url:
                    ip = response.json().get('ip', 'N/A')
                elif 'ipinfo' in test_url or 'amazonaws' in test_url:
                    ip = response.text.strip()
                else:
                    ip = response.json().get('origin', 'N/A')
                print(f"  代理IP: {ip}")
            except:
                print(f"  代理IP: {response.text.strip()[:50]}")
            return end_time - start_time
        else:
            print(f"✗ 代理不可用，状态码: {response.status_code}")
            # 详细的错误说明
            if response.status_code == 403:
                print(f"  原因: 禁止访问 - 可能是账号过期、欠费或IP被封")
            elif response.status_code == 407:
                print(f"  原因: 需要代理认证 - 用户名/密码错误或格式问题")
            elif response.status_code == 502:
                print(f"  原因: 网关错误 - 代理服务器无法连接到目标网站")
            print(f"  响应内容: {response.text[:200]}")
            return None
    except requests.exceptions.ProxyError as e:
        print(f"✗ 代理连接错误: {str(e)}")
        return None
    except requests.exceptions.Timeout as e:
        print(f"✗ 代理超时: {str(e)}")
        return None
    except Exception as e:
        print(f"✗ 代理测试失败: {str(e)}")
        return None

# 示例使用
print("本地IP:")
test_local_ip()
print("代理IP:")
test_proxy_availability(proxy_url)
print("新代理IP:")
test_proxy_availability(new_proxy_url1)


