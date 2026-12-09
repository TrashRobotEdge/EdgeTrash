

Commandes pour obtenir informations sur Pi4/Pi5


```bash
echo '== MODELE';      tr -d '\0' </proc/device-tree/model; echo
echo '== REVISION';    grep -E 'Revision|Model' /proc/cpuinfo
echo '== FIRMWARE';    vcgencmd version; vcgencmd bootloader_version
echo '== OS';          grep PRETTY_NAME /etc/os-release; uname -a; getconf LONG_BIT
echo '== CPU';         lscpu
echo '== CPU FEATURES'; grep -m1 Features /proc/cpuinfo
echo '== RAM';         free -h; vcgencmd get_mem arm; vcgencmd get_mem gpu
echo '== FREQ';        vcgencmd get_config arm_freq; cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq
echo '== GOVERNOR';    cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors
echo '== CAPTEURS';    vcgencmd measure_temp; vcgencmd measure_clock arm; vcgencmd measure_volts core; vcgencmd get_throttled
echo '== THERMAL SYSFS'; cat /sys/class/thermal/thermal_zone0/temp
echo '== USB';         lsusb; lsusb -t
echo '== PCIE';        sudo lspci -vv | grep -E '^[0-9]|LnkCap:|LnkSta:'
echo '== PYTHON/GCC';  python3 --version; gcc --version | head -1
echo '== DISQUE';      df -h /; cat /sys/block/mmcblk0/device/name 2>/dev/null
```

Sur Pi5 uniquement
```bash
echo '== PMIC'; vcgencmd pmic_read_adc 2>&1 | head -3
```