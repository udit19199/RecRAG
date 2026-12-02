Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=76f231802956f518 ===
Gold sentences and facts:
Sentence 0: Operating System Version ( s ) Location Unix , Unix - like , POSIX / etc / hosts Microsoft Windows 3.1 % WinDir % \ HOSTS 95 , 98 , ME % WinDir % \ hosts NT , 2000 , XP , 2003 , Vista , 2008 , 7 , 2012 , 8 , 10 % SystemRoot % \ System32 \ drivers \ etc \ hosts Windows Mobile , Windows Phone Registry key under HKEY_LOCAL_MACHINE \ Comm \ Tcpip \ Hosts Apple Macintosh 9 and earlier Preferences or System folder Mac OS X 10.0 -- 10.1. 5 ( Added through NetInfo or niload ) Mac OS X 10.2 and newer / etc / hosts ( a symbolic link to / private / etc / hosts ) Novell NetWare SYS : etc \ hosts OS / 2 & eComStation `` bootdrive '' : \ mptn \ etc \ Symbian Symbian OS 6.1 -- 9.0 C : \ system \ data \ hosts Symbian OS 9.1 + C : \ private \ 10000882 \ hosts MorphOS NetStack ENVARC : sys / net / hosts AmigaOS < 4 AmiTCP : db / hosts DEVS : Internet / hosts AROS ENVARC : AROSTCP / db / hosts Android / etc / hosts ( a symbolic link to / system / etc / hosts ) iOS iOS 2.0 and newer / etc / hosts ( a symbolic link to / private / etc / hosts ) TOPS - 20 < SYSTEM > HOSTS. TXT Plan 9 / lib / ndb / hosts BeOS / boot / beos / etc / hosts Haiku / boot / common / settings / network / hosts OpenVMS UCX UCX $ HOST TCPware TCPIP $ HOST RISC OS 3.7 , 5 ! Boot. Resources. ! Internet. files. Hosts later boot sequence ! Boot. Choices. Hardware. Disabled. Internet. Files. Hosts
  Fact 0.0: The hosts file on Unix, Unix-like, and POSIX systems is at /etc/hosts
  Fact 0.1: On Microsoft Windows 3.1 the hosts file is at %WinDir%\HOSTS
  Fact 0.2: On Windows 95, 98, and ME the hosts file is at %WinDir%\hosts
  Fact 0.3: On Windows NT, 2000, XP, 2003, Vista, 2008, 7, 2012, 8, and 10 the hosts file is at %SystemRoot%\System32\drivers\etc\hosts
  Fact 0.4: On Windows Mobile and Windows Phone the hosts entry is a registry key under HKEY_LOCAL_MACHINE\Comm\Tcpip\Hosts
  Fact 0.5: On Apple Macintosh 9 and earlier the hosts file is in the Preferences or System folder
  Fact 0.6: On Mac OS X 10.0 to 10.1.5 the hosts file was added through NetInfo or niload
  Fact 0.7: On Mac OS X 10.2 and newer the hosts file is /etc/hosts, a symbolic link to /private/etc/hosts
  Fact 0.8: On Novell NetWare the hosts file is at SYS:etc\hosts
  Fact 0.9: On OS/2 and eComStation the hosts file is at the bootdrive path \mptn\etc\
  Fact 0.10: On Symbian OS 6.1 to 9.0 the hosts file is at C:\system\data\hosts
  Fact 0.11: On Symbian OS 9.1 and later the hosts file is at C:\private\10000882\hosts
  Fact 0.12: On MorphOS (NetStack) the hosts file is at ENVARC:sys/net/hosts
  Fact 0.13: On AmigaOS before 4 the hosts file is at AmiTCP:db/hosts or DEVS:Internet/hosts
  Fact 0.14: On AROS the hosts file is at ENVARC:AROSTCP/db/hosts
  Fact 0.15: On Android the hosts file is /etc/hosts, a symbolic link to /system/etc/hosts
  Fact 0.16: On iOS 2.0 and newer the hosts file is /etc/hosts, a symbolic link to /private/etc/hosts
  Fact 0.17: On TOPS-20 the hosts file is <SYSTEM>HOSTS.TXT
  Fact 0.18: On Plan 9 the hosts file is /lib/ndb/hosts
  Fact 0.19: On BeOS the hosts file is /boot/beos/etc/hosts
  Fact 0.20: On Haiku the hosts file is /boot/common/settings/network/hosts
  Fact 0.21: On OpenVMS with UCX the hosts file is UCX$HOST
  Fact 0.22: On OpenVMS with TCPware the hosts file is TCPIP$HOST
  Fact 0.23: On RISC OS 3.7 and 5 the hosts file is at !Boot.Resources.!Internet.files.Hosts, loaded in the later boot sequence
  Fact 0.24: On RISC OS the disabled hosts file is at !Boot.Choices.Hardware.Disabled.Internet.Files.Hosts

Retrieved items:
<item 1>
Domain name
Below these levels , the next domain name component has been used to designate a particular host server . Therefore , ftp.example.com might be an FTP server ,
www.example.com would be a World Wide Web server , and mail.example.com could be an email server , each intended to perform only the implied function . Modern
technology allows multiple physical servers with either different ( cf . load balancing ) or even identical addresses ( cf . anycast ) to serve a single
hostname or domain name , or multiple domain names to be served by a single computer . The latter is very popular in Web hosting service centers , where service
providers host the websites of many organizations on just a few servers . The hierarchical DNS labels or components of domain names are separated in a fully
qualified name by the full stop ( dot , . ) . Internationalized domain names Main article : Internationalized domain name The character set allowed in the
Domain Name System is based on ASCII and does not allow the representation of names and words of many languages in their native scripts or alphabets . ICANN
approved the Internationalized domain name ( IDNA ) system , which maps Unicode strings used in application user interfaces into the valid DNS character set by
an encoding called Punycode .
</item 1>

<item 2>
Windows Defender
Resource Manager Hyper - V Server Core Architecture Architecture of Windows NT Startup process NT Vista CSRSS Desktop Window Manager Portable Executable EXE DLL
Enhanced Write Filter Graphics Device Interface hal. dll I / O request packet Imaging Format Kernel Transaction Manager Library files Logical Disk Manager LSASS
MinWin NTLDR Ntoskrnl. exe Object Manager Open XML Paper Specification Registry Resource Protection Security Account Manager Server Message Block Shadow Copy
SMSS System Idle Process USER WHEA Win32 console Winlogon WinUSB Security Security and Maintenance BitLocker Data Execution Prevention Family Safety Kernel
Patch Protection Mandatory Integrity Control Protected Media Path User Account Control User Interface Privilege Isolation Windows Defender Windows Firewall
Compatibility COMMAND.COM Virtual DOS machine Windows on Windows WoW64 Windows Subsystem for Linux API Active Scripting WSH VBScript JScript COM ActiveX ActiveX
Document COM Structured storage DCOM OLE OLE Automation Transaction Server DirectX .
</item 2>

<item 3>
hosts (file)
5 ( Added through NetInfo or niload ) Mac OS X 10.2 and newer / etc / hosts ( a symbolic link to / private / etc / hosts ) Novell NetWare SYS : etc \ hosts OS /
2 & eComStation `` bootdrive '' : \ mptn \ etc \ Symbian Symbian OS 6.1 -- 9.0 C : \ system \ data \ hosts Symbian OS 9.1 + C : \ private \ 10000882 \ hosts
MorphOS NetStack ENVARC : sys / net / hosts AmigaOS < 4 AmiTCP : db / hosts DEVS : Internet / hosts AROS ENVARC : AROSTCP / db / hosts Android / etc / hosts ( a
symbolic link to / system / etc / hosts ) iOS iOS 2.0 and newer / etc / hosts ( a symbolic link to / private / etc / hosts ) TOPS - 20 < SYSTEM > HOSTS.
</item 3>

<item 4>
Windows Defender
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 4>

<item 5>
hosts (file)
Hosts ( file ) - wikipedia Hosts ( file ) Jump to : navigation , search For other uses , see Host ( disambiguation ) . The computer file hosts is an operating
system file that maps hostnames to IP addresses . It is a plain text file . Originally a file named HOSTS. TXT was manually maintained and made available via
file sharing by Stanford Research Institute for the ARPANET membership , containing the hostnames and address of hosts as contributed for inclusion by member
organizations . The Domain Name System , first described in 1983 and implemented in 1984 , automated the publication process and provided instantaneous and
dynamic hostname resolution in the rapidly growing network . In modern operating systems , the hosts file remains an alternative name resolution mechanism ,
configurable often as part of facilities such as the Name Service Switch as either the primary method or as a fallback method . Contents ( hide ) 1 Purpose 2
File content 3 Location in the file system 4 History 5 Extended applications 6 Security issues 7 See also 8 References 9 External links Purpose ( edit ) The
hosts file is one of several system facilities that assists in addressing network nodes in a computer network .
</item 5>

<item 6>
Address Resolution Protocol
COM Command Prompt Windows PowerShell Recovery Console File system navigation cd ( chdir ) dir popd pushd tree File management attrib cacls cipher compact copy
del ( erase ) deltree expand icacls makecab md ( mkdir ) move rd ( rmdir ) recover ren ( rename ) replace rmdir robocopy xcopy Disk management chkdsk convert
defrag diskcomp diskcopy diskpart fdisk format label subst scandisk sys vol vssadmin Processes exit kill powercfg runas sc shutdown start taskkill tasklist
Registry assoc ftype reg regini regsvr32 User environment date mode path set setx time title ver whoami File contents comp edlin fc find findstr print type
Scripting choice clip cscript doskey echo for goto if more pause prompt rem Networking arp getmac hostname ipconfig net use netsh netstat nslookup PathPing ping
route tracert Maintenance and care driverquery msiexec ntbackup sfc systeminfo w32tm WBAdmin winsat wmic Boot management bcdedit bootcfg fixboot fixmbr Software
development debug exe2bin QBasic Miscellaneous cls help List of DOS commands Environment variables Retrieved from `` https://en.wikipedia.org/w/index.
</item 6>

<item 7>
Windows Defender
Penton . Retrieved May 9 , 2015 . Jump up ^ `` Error message when you start a Windows Vista - based computer : ' Windows has blocked some startup programs ' ''
. Support . Microsoft . September 23 , 2011 . Archived from the original on April 7 , 2015 . Retrieved April 26 , 2017 . Jump up ^ Microsoft Standalone System
Sweeper Jump up ^ `` Windows Defender Offline '' . Microsoft.com . Microsoft . Retrieved 1 January 2012 . Jump up ^ `` Help protect my PC with Windows Defender
Offline '' Microsoft . Accessed 4 October 2016 Jump up ^ Anthony , Sebastian ( 9 May 2017 ) . `` Massive vulnerability in Windows Defender leaves most Windows
PCs vulnerable '' . Ars Technica . Condé Nast . Jump up ^ `` Microsoft Security Advisory 4022344 '' . TechNet . Microsoft . 8 May 2017 . External links ( edit )
Microsoft Security Portal ( hide ) Microsoft security products Numbers in brackets are the years of the initial release of the product . For Windows Windows
Firewall ( 2001 ) Baseline
</item 7>

<item 8>
hosts (file)
wikipedia.org/w/index.php?title=Hosts_(file)&oldid=833616207 '' Categories : Domain name system Configuration files Hidden categories : Articles needing
additional references from April 2017 All articles needing additional references Pages using RFC magic links Talk Contents About Wikipedia Català Deutsch
Ελληνικά Español فارسی Français 한국어 עברית Lumbaart Magyar 日本 語 Polski Português Русский Svenska தமிழ் Türkçe Українська 吴语 中文 12 more Edit links This page was
last edited on 1 April 2018 , at 16 : 33 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using
this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 8>

<item 9>
hosts (file)
Comment lines may be included ; they are indicated by an octothorpe ( # ) in the first position of such lines . Entirely blank lines in the file are ignored .
For example , a typical hosts file may contain the following : 127.0. 0.1 localhost loopback : : 1 localhost This example only contains entries for the loopback
addresses of the system and their host names , a typical default content of the hosts file . The example illustrates that an IP address may have multiple host
names ( localhost and loopback ) , and that a host name may be mapped to both IPv4 and IPv6 IP addresses , as shown on the first and second lines respectively .
Location in the file system ( edit ) The location of the hosts file in the file system hierarchy varies by operating system . It is usually named hosts ,
without an extension .
</item 9>

<item 10>
Address Resolution Protocol
wikipedia.org/w/index.php?title=Address_Resolution_Protocol&oldid=837015833 '' Categories : Windows commands Internet Standards Address Resolution Protocol
Hidden categories : Webarchive template wayback links CS1 maint : Uses authors parameter Wikipedia articles needing clarification from October 2016 Talk
Contents About Wikipedia Aragonés Български Bosanski Català Čeština Dansk Deutsch Eesti Ελληνικά Español Euskara فارسی Français Galego 한국어 हिन्दी Hrvatski
Bahasa Indonesia Italiano עברית Latviešu Magyar മലയാളം Монгол Nederlands 日本 語 Norsk Norsk nynorsk Polski Português Русский Simple English Slovenčina Српски /
srpski Suomi Svenska Türkçe Українська Tiếng Việt Yorùbá 中文 33 more Edit links This page was last edited on 18 April 2018 , at 05 : 58 .
</item 10>

<item 11>
Windows Defender
Update Windows Insider WinRE WMI Apps Alarms & Clock Calculator Calendar Camera Character Map Cortana Edge Fax and Scan Feedback Hub Get Help Groove Music
Magnifier Mail Messaging Maps Media Player Movies & TV Mobility Center Money News Narrator Notepad OneDrive OneNote Paint Paint 3D People Phone Companion Photos
Quick Assist Snipping Tool Speech Recognition Skype Sports Sticky Notes View 3D Store Tips Voice Recorder Wallet Weather Windows To Go Windows Story Remix
WordPad Xbox Shell Action Center Aero AutoPlay AutoRun ClearType Explorer Search Indexing Service IFilter Saved search Namespace Special folder Start menu
Taskbar Task View Windows Spotlight Windows XP visual styles Services Service Control Manager BITS CLFS Multimedia Class Scheduler Shadow Copy Task Scheduler
Error Reporting Wireless Zero Configuration File systems CDFS DFS exFAT IFS FAT NTFS Hard link Junction point Mount Point Reparse point Symbolic link TxF EFS
ReFS UDF Server Domains Active Directory DNS Group Policy Roaming user profiles Folder redirection Distributed Transaction Coordinator MSMQ Windows Media
Services Rights Management Services IIS Remote Desktop Services WSUS SharePoint Network Access Protection PWS DFS Replication Remote Differential Compression
Print Services for UNIX Remote Installation Services Windows Deployment Services System Resource Manager Hyper - V Server Core Architecture Architecture of
Windows NT Startup process NT Vista CSRSS Desktop Window
</item 11>

<item 12>
hosts (file)
History of BIND . Retrieved 2017 - 07 - 01 . Jump up ^ `` Cisco Networking Academy Program : First - Year Companion Guide '' , Cisco Systems , Inc. , 2002 ( 2nd
Edition ) , page 676 , ISBN 1 - 58713 - 025 - 4 Jump up ^ `` Linux Network Administrators Guide : Writing hosts and networks files '' . Retrieved May 16 , 2010
. Jump up ^ `` Hosts File '' . Retrieved August 10 , 2011 . Jump up ^ `` Microsoft KB Q314053 : TCP / IP and NBT configuration parameters for Windows XP '' .
Retrieved August 28 , 2010 . Jump up ^ `` Microsoft KB 972034 Revision 2.0 : default hosts files '' . Retrieved August 28 , 2010 . ^ Jump up to : `` Mac OS X :
How to Add Hosts to Local Hosts File '' . Retrieved August 28 , 2010 . ^ Jump up to : `` The Haiku / BeOS Tip Server '' . Retrieved November 30 , 2012 .
</item 12>

<item 13>
hosts (file)
Network nodes typically had one address and could have many names . As local area TCP / IP computer networks gained popularity , however , the maintenance of
hosts files became a larger burden on system administrators as networks and network nodes were being added to the system with increasing frequency .
Standardization efforts , such as the format specification of the file HOSTS. TXT in RFC 952 , and distribution protocols , e.g. , the hostname server described
in RFC 953 , helped with these problems , but the centralized and monolithic nature of hosts files eventually necessitated the creation of the distributed
Domain Name System ( DNS ) . On some old systems a file named networks is present that has similar to hosts file functions containing names of networks .
Extended applications ( edit ) In its function of resolving host names , the hosts file may be used to define any hostname or domain name for use in the local
system . Redirecting local domains Some web service and intranet developers and administrators define locally defined domains in a LAN for various purposes ,
such as accessing the company 's internal resources or to test local websites in development .
</item 13>

<item 14>
Address Resolution Protocol
at 05 : 58 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 14>

<item 15>
hosts (file)
Retrieved November 30 , 2012 . Jump up ^ RISC OS 6.14 Jump up ^ `` Remove Trojan. Qhosts -- Symantec '' . Retrieved May 16 , 2010 . External links ( edit )
Windows TCP / IP in Windows 2000 Professional Microsoft TCP / IP Host Name Resolution Order Blocking Unwanted Connections with a Hosts File ( Creative Commons
License ) Solution if Windows stops you from modifying the Hosts file or the Lmhosts file in Windows Vista / 7 / 8 Beginners Guide on Editing Hosts File List of
Microsoft related domains that Windows wo n't redirect Mac How to block unwanted domains with a HOSTS file on Mac OS X 10.2 or later `` Gas Mask '' - Hosts file
manager for Mac OS X Linux Block unwanted advertisements with / etc / hosts file on Linux Retrieved from `` https://en.wikipedia.org/w/index.
</item 15>

<item 16>
Domain name
Use in web site hosting The domain name is a component of a uniform resource locator ( URL ) used to access web sites , for example : URL :
http://www.example.net/index.html Top - level domain : net Second - level domain : example Host name : www A domain name may point to multiple IP addresses to
provide server redundancy for the services offered , a feature that is used to manage the traffic of large , popular web sites . Web hosting services , on the
other hand , run servers that are typically assigned only one or a few addresses while serving websites for many domains , a technique referred to as virtual
web hosting . Such IP address overloading requires that each request identifies the domain name being referenced , for instance by using the HTTP request header
field Host : , or Server Name Indication . Abuse and regulation Critics often claim abuse of administrative power over domain names . Particularly noteworthy
was the VeriSign Site Finder system which redirected all unregistered . com and . net domains to a VeriSign webpage .
</item 16>

<item 17>
hosts (file)
Internet resource blocking Entries in the hosts file may be used to block online advertising , or the domains of known malicious resources and servers that
contain spyware , adware , and other malware . This may be achieved by adding entries for those sites to redirect requests to another address that does not
exist or to a harmless destination . Commercial software applications may be used to populate the hosts file with entries of known undesirable Internet
resources automatically . Security issues ( edit ) The hosts file may present an attack vector for malicious software . The file may be modified , for example ,
by adware , computer viruses , or trojan horse software to redirect traffic from the intended destination to sites hosting malicious or unwanted content . The
widespread computer worm Mydoom. B blocked users from visiting sites about computer security and antivirus software and also affected access from the
compromised computer to the Microsoft Windows Update website . See also ( edit ) DNSBL , a DNS - based blackhole list Content - control software Ad filtering
References ( edit ) Jump up ^ Internet Systems Consortium . `` The Most Widely Used Name Server Software : BIND '' . History of BIND . Retrieved 2017 - 07 - 01
.
</item 17>

<item 18>
hosts (file)
It is a common part of an operating system 's Internet Protocol ( IP ) implementation , and serves the function of translating human - friendly hostnames into
numeric protocol addresses , called IP addresses , that identify and locate a host in an IP network . In some operating systems , the contents of the hosts file
is used preferentially to other name resolution methods , such as the Domain Name System ( DNS ) , but many systems implement name service switches , e.g. ,
nsswitch. conf for Linux and Unix , to provide customization . Unlike remote DNS resolvers , the hosts file is under the direct control of the local computer 's
administrator . File content ( edit ) This section needs additional citations for verification . Please help improve this article by adding citations to
reliable sources . Unsourced material may be challenged and removed . ( April 2017 ) ( Learn how and when to remove this template message ) The hosts file
contains lines of text consisting of an IP address in the first text field followed by one or more host names . Each field is separated by white space -- tabs
are often preferred for historical reasons , but spaces are also used .
</item 18>

<item 19>
hosts (file)
TXT Plan 9 / lib / ndb / hosts BeOS / boot / beos / etc / hosts Haiku / boot / common / settings / network / hosts OpenVMS UCX UCX $ HOST TCPware TCPIP $ HOST
RISC OS 3.7 , 5 ! Boot. Resources. ! Internet. files. Hosts later boot sequence ! Boot. Choices. Hardware. Disabled. Internet. Files. Hosts History ( edit ) The
ARPANET , the predecessor of the Internet , had no distributed host name database . Each network node maintained its own map of the network nodes as needed and
assigned them names that were memorable to the users of the system . There was no method for ensuring that all references to a given node in a network were
using the same name , nor was there a way to read the hosts file of another computer to automatically obtain a copy . The small size of the ARPANET kept the
administrative overhead small to maintain an accurate hosts file . Network nodes typically had one address and could have many names .
</item 19>

<item 20>
hosts (file)
It is usually named hosts , without an extension . Operating System Version ( s ) Location Unix , Unix - like , POSIX / etc / hosts Microsoft Windows 3.1 %
WinDir % \ HOSTS 95 , 98 , ME % WinDir % \ hosts NT , 2000 , XP , 2003 , Vista , 2008 , 7 , 2012 , 8 , 10 % SystemRoot % \ System32 \ drivers \ etc \ hosts
Windows Mobile , Windows Phone Registry key under HKEY_LOCAL_MACHINE \ Comm \ Tcpip \ Hosts Apple Macintosh 9 and earlier Preferences or System folder Mac OS X
10.0 -- 10.1.
</item 20>
=== END ITEM id=76f231802956f518 ===

=== ITEM id=187f4da238d356dd ===
Gold sentences and facts:
Sentence 0: Year Film Nominees 2001 ( 74th ) Shrek Aron Warner Jimmy Neutron : Boy Genius Steve Oedekerk and John A. Davis Monsters , Inc . Pete Docter and John Lasseter 2002 ( 75th ) Spirited Away Hayao Miyazaki Ice Age Chris Wedge Lilo & Stitch Chris Sanders Spirit : Stallion of the Cimarron Jeffrey Katzenberg Treasure Planet Ron Clements 2003 ( 76th ) Finding Nemo Andrew Stanton Brother Bear Aaron Blaise and Robert Walker The Triplets of Belleville Sylvain Chomet ( 77th ) The Incredibles Brad Bird Shark Tale Bill Damaschke Shrek 2 Andrew Adamson 2005 ( 78th ) Wallace & Gromit : The Curse of the Were - Rabbit Nick Park and Steve Box Howl 's Moving Castle Hayao Miyazaki Corpse Bride Mike Johnson and Tim Burton 2006 ( 79th ) Happy Feet George Miller Cars John Lasseter Monster House Gil Kenan 2007 ( 80th ) Ratatouille Brad Bird Persepolis Marjane Satrapi and Vincent Paronnaud Surf 's Up Ash Brannon and Chris Buck 2008 ( 81st ) WALL - E Andrew Stanton Bolt Chris Williams and Byron Howard Kung Fu Panda John Stevenson and Mark Osborne 2009 ( 82nd ) Up Pete Docter Coraline Henry Selick Fantastic Mr. Fox Wes Anderson The Princess and the Frog John Musker and Ron Clements The Secret of Kells Tomm Moore
  Fact 0.0: At the 2001 (74th) list, Shrek was nominated with Aron Warner as nominee.
  Fact 0.1: At the 2001 (74th) list, Jimmy Neutron: Boy Genius was nominated with Steve Oedekerk and John A. Davis as nominees.
  Fact 0.2: At the 2001 (74th) list, Monsters, Inc. was nominated with Pete Docter and John Lasseter as nominees.
  Fact 0.3: At the 2002 (75th) list, Spirited Away was nominated with Hayao Miyazaki as nominee.
  Fact 0.4: At the 2002 (75th) list, Ice Age was nominated with Chris Wedge as nominee.
  Fact 0.5: At the 2002 (75th) list, Lilo & Stitch was nominated with Chris Sanders as nominee.
  Fact 0.6: At the 2002 (75th) list, Spirit: Stallion of the Cimarron was nominated with Jeffrey Katzenberg as nominee.
  Fact 0.7: At the 2002 (75th) list, Treasure Planet was nominated with Ron Clements as nominee.
  Fact 0.8: At the 2003 (76th) list, Finding Nemo was nominated with Andrew Stanton as nominee.
  Fact 0.9: At the 2003 (76th) list, Brother Bear was nominated with Aaron Blaise and Robert Walker as nominees.
  Fact 0.10: At the 2003 (76th) list, The Triplets of Belleville was nominated with Sylvain Chomet as nominee.
  Fact 0.11: At the (77th) list, The Incredibles was nominated with Brad Bird as nominee.
  Fact 0.12: At the (77th) list, Shark Tale was nominated with Bill Damaschke as nominee.
  Fact 0.13: At the (77th) list, Shrek 2 was nominated with Andrew Adamson as nominee.
  Fact 0.14: At the 2005 (78th) list, Wallace & Gromit: The Curse of the Were-Rabbit was nominated with Nick Park and Steve Box as nominees.
  Fact 0.15: At the 2005 (78th) list, Howl's Moving Castle was nominated with Hayao Miyazaki as nominee.
  Fact 0.16: At the 2005 (78th) list, Corpse Bride was nominated with Mike Johnson and Tim Burton as nominees.
  Fact 0.17: At the 2006 (79th) list, Happy Feet was nominated with George Miller as nominee.
  Fact 0.18: At the 2006 (79th) list, Cars was nominated with John Lasseter as nominee.
  Fact 0.19: At the 2006 (79th) list, Monster House was nominated with Gil Kenan as nominee.
  Fact 0.20: At the 2007 (80th) list, Ratatouille was nominated with Brad Bird as nominee.
  Fact 0.21: At the 2007 (80th) list, Persepolis was nominated with Marjane Satrapi and Vincent Paronnaud as nominees.
  Fact 0.22: At the 2007 (80th) list, Surf's Up was nominated with Ash Brannon and Chris Buck as nominees.
  Fact 0.23: At the 2008 (81st) list, WALL-E was nominated with Andrew Stanton as nominee.
  Fact 0.24: At the 2008 (81st) list, Bolt was nominated with Chris Williams and Byron Howard as nominees.
  Fact 0.25: At the 2008 (81st) list, Kung Fu Panda was nominated with John Stevenson and Mark Osborne as nominees.
  Fact 0.26: At the 2009 (82nd) list, Up was nominated with Pete Docter as nominee.
  Fact 0.27: At the 2009 (82nd) list, Coraline was nominated with Henry Selick as nominee.
  Fact 0.28: At the 2009 (82nd) list, Fantastic Mr. Fox was nominated with Wes Anderson as nominee.
  Fact 0.29: At the 2009 (82nd) list, The Princess and the Frog was nominated with John Musker and Ron Clements as nominees.
  Fact 0.30: At the 2009 (82nd) list, The Secret of Kells was nominated with Tomm Moore as nominee.

Retrieved items:
<item 1>
Academy Award for Best Animated Feature
Fox Anomalisa My Life as a Zucchini Traditionally - animated nominees ( edit ) Disney ( edit ) Lilo & Stitch Treasure Planet Brother Bear The Princess and the
Frog Studio Ghibli ( edit ) Spirited Away Howl 's Moving Castle The Wind Rises The Tale of the Princess Kaguya When Marnie Was There The Red Turtle Les
Armateurs ( edit ) The Triplets of Belleville The Secret of Kells Ernest & Celestine Cartoon Saloon ( edit ) The Secret of Kells Song of the Sea The Breadwinner
Other films ( edit ) Spirit : Stallion of the Cimarron Persepolis The Illusionist Chico and Rita A Cat in Paris Boy and the World Loving Vincent Foreign
language films ( edit ) The Academy Awards have also nominated a number of non-English - language films .
</item 1>

<item 2>
Academy Award for Best Animated Feature
The Academy Award for Best Animated Feature was first given out at the 74th Academy Awards , held on March 24 , 2002 . The Academy included a rule that stated
that the award would not be presented in a year in which fewer than eight eligible films opened in theaters . People in the animation industry and fans
expressed hope that the prestige from this award and the resulting boost to the box office would encourage the increased production of animated features . Some
members and fans have criticized the award , however , saying it is only intended to prevent animated films from having a chance of winning Best Picture .
DreamWorks had advertised heavily during the holiday 2001 season for Shrek , but was disappointed when the rumored Best Picture nomination did not materialize ,
though it was nominated for and ended up winning the inaugural Best Animated Feature award. . the Shrek franchise to date is most succsfull franchise with one
win and three nomtied .
</item 2>

<item 3>
Academy Award for Best Animated Feature
The Academy Award for Best Animated Feature was first awarded in 2002 for films made in 2001 . The entire AMPAS membership has been eligible to choose the
winner since the award 's inception . If there are sixteen or more films submitted for the category , the winner is voted from a shortlist of five films , which
has happened eight times , otherwise there will only be three films on the shortlist . Additionally , eight eligible animated features must have been
theatrically released in Los Angeles County within the calendar year for this category to be activated . Animated films can be nominated for other categories ,
but have rarely been so ; Beauty and the Beast ( 1991 ) was the first animated film ever nominated for Best Picture . Up ( 2009 ) and Toy Story 3 ( 2010 ) also
received Best Picture nominations after the Academy expanded the number of nominees from five to ten . Waltz with Bashir ( 2008 ) is the only animated film ever
nominated for Best Foreign Language Film ( though it did not receive a nomination for Best Animated Feature ) .
</item 3>

<item 4>
Academy Award for Best Animated Feature
The Nightmare Before Christmas ( 1993 ) and Kubo and the Two Strings ( 2016 ) are the only two animated films to ever be nominated for Best Visual Effects .
Contents ( hide ) 1 History 2 Winners and nominations 2.1 2000s 2.2 2010s 2.3 Multiple wins 2.4 Multiple nominations 3 Studio breakdown 3.1 Computer - animated
nominees 3.1. 1 Pixar 3.1. 2 Disney 3.1. 3 DreamWorks Animation 3.1. 4 Nickelodeon 3.1. 5 Blue Sky 3.1. 6 Other films 3.2 Stop - motion nominees 3.2. 1 Aardman
3.2. 2 Laika 3.2. 3 Tim Burton 3.2. 4 Other films 3.3 Traditionally - animated nominees 3.3. 1 Disney 3.3. 2 Studio Ghibli 3.3. 3 Les Armateurs 3.3. 4 Cartoon
Saloon 3.3.
</item 4>

<item 5>
Academy Award for Best Animated Feature
Band of Misfits , Shaun the Sheep Movie Nickelodeon Jimmy Neutron : Boy Genius , Rango Laika 0 5 Corpse Bride , Coraline , ParaNorman , The Boxtrolls , Kubo and
the Two Strings Les Armateurs The Triplets of Belleville , The Secret of Kells , Ernest & Celestine Fox Ice Age , Fantastic Mr. Fox , Ferdinand Cartoon Saloon
The Secret of Kells , Song of the Sea , The Breadwinner Sony Surf 's Up , The Pirates ! Band of Misfits Blue Sky Ice Age , Ferdinand Tim Burton Corpse Bride ,
Frankenweenie Computer - animated nominees ( edit ) Pixar ( edit ) Monsters , Inc .
</item 5>

<item 6>
Academy Award for Best Animated Feature
Book Portal Academy Award for Best Animated Feature Shrek -- Aron Warner ( 2001 ) Spirited Away -- Hayao Miyazaki ( 2002 ) Finding Nemo -- Andrew Stanton ( 2003
) The Incredibles -- Brad Bird ( 2004 ) Wallace & Gromit : The Curse of the Were - Rabbit -- Nick Park and Steve Box ( 2005 ) Happy Feet -- George Miller ( 2006
) Ratatouille -- Brad Bird ( 2007 ) WALL - E -- Andrew Stanton ( 2008 ) Up -- Pete Docter ( 2009 ) Toy Story 3 -- Lee Unkrich ( 2010 ) Rango -- Gore Verbinski (
2011 ) Brave -- Mark Andrews and Brenda Chapman ( 2012 ) Frozen -- Chris Buck , Jennifer Lee , and Peter Del Vecho ( 2013 ) Big Hero 6 -- Don Hall , Chris
Williams , and Roy Conli ( 2014 ) Inside Out -- Pete Docter and Jonas Rivera ( 2015 ) Zootopia -- Byron Howard , Rich Moore , and Clark Spencer ( 2016 )
Retrieved from `` https://en.wikipedia.org/w/index.
</item 6>

<item 7>
Academy Award for Best Animated Feature
3 Les Armateurs 3.3. 4 Cartoon Saloon 3.3. 5 Other films 4 Foreign language films 5 Events 6 See also 7 External links History ( edit ) For much of the Academy
Awards ' history , AMPAS was resistant to the idea of a regular Oscar for animated features considering there were simply too few produced to justify such
consideration . Instead , the Academy occasionally bestowed special Oscars for exceptional productions , usually for Walt Disney Pictures , such as for Snow
White and the Seven Dwarfs in 1938 , and the Special Achievement Academy Award for the live action / animated hybrid Who Framed Roger Rabbit in 1989 and Toy
Story in 1996 . In fact , prior to the creation of the award , only one animated film received a Best Picture nomination : 1991 's Beauty and the Beast , also
by Walt Disney Pictures . By 2001 , the rise of sustained competitors to Disney in the feature animated film market , such as DreamWorks Animation ( ironically
, founded by former Disney executive Jeffrey Katzenberg ) , created an increase of film releases of significant annual number enough for AMPAS to reconsider .
</item 7>

<item 8>
Academy Award for Best Animated Feature
In 2009 , when the nominee slots for Best Picture were doubled to ten , Up was nominated for both Best Animated Feature and Best Picture at the 82nd Academy
Awards , the first film to do so since the creation of the Animated Feature category . This feat was repeated the following year by Toy Story 3 . Since 2010
onward , with the increasing competitiveness of the Animated Feature category , Pixar ( a perennial nominee ) did not receive nominations for several recent
films considering the studio has released films of more mixed critical reaction and box office earnings , while Pixar 's sister studio Disney Animation won
their first three awards . In 2010 , the Academy enacted a new rule regarding the performance capture technique employed in films such as Disney 's A Christmas
Carol from Robert Zemeckis and The Adventures of Tintin from Steven Spielberg , and how they might not be eligible in this category in the future . This rule
was possibly made to prevent nominations of live - action films that rely heavily on motion capture , such as James Cameron 's Avatar . When the category was
first instated , the nomination went to the person ( s ) most involved in creating the winning film .
</item 8>

<item 9>
Academy Award for Best Animated Feature
and Kristine Belson Despicable Me 2 Pierre Coffin , Chris Renaud , and Chris Meledandri Ernest & Celestine Benjamin Renner and Didier Brunner The Wind Rises
Hayao Miyazaki and Toshio Suzuki 2014 ( 87th ) Big Hero 6 Don Hall , Chris Williams , and Roy Conli The Boxtrolls Anthony Stacchi , Graham Annable , and Travis
Knight How to Train Your Dragon 2 Dean DeBlois and Bonnie Arnold Song of the Sea Tomm Moore and Paul Young The Tale of the Princess Kaguya Isao Takahata and
Yoshiaki Nishimura 2015 ( 88th ) Inside Out Pete Docter and Jonas Rivera Anomalisa Charlie Kaufman , Duke Johnson , and Rosa Tran Boy and the World Alê Abreu
Shaun the Sheep Movie Mark Burton and Richard Starzak When Marnie Was There Hiromasa Yonebayashi and Yoshiaki Nishimura 2016 ( 89th ) Zootopia Byron Howard ,
Rich Moore , and Clark Spencer Kubo and the Two Strings Travis Knight and Arianne Sutner Moana John Musker , Ron Clements ,
</item 9>

<item 10>
Academy Award for Best Animated Feature
Spirited Away ( Japanese ) The Triplets of Belleville ( French ) Howl 's Moving Castle ( Japanese ) Persepolis ( French ) The Illusionist ( French ) Chico and
Rita ( Spanish ) A Cat in Paris ( French ) Ernest & Celestine ( French ) The Wind Rises ( Japanese ) The Tale of the Princess Kaguya ( Japanese ) Boy and the
World ( Portuguese ) When Marnie Was There ( Japanese ) My Life as a Zucchini ( French ) All the Japanese films on this list have also been released with
English - language dubbing . Events ( edit ) Jump up ^ ( 1 ) Jump up ^ `` ' Shrek ' wins for animated feature '' . USA Today . Associated Press . March 25 ,
2002 . Retrieved March 29 , 2012 . Jump up ^ `` 100 Greatest Movies , TV Shows , and More '' . Entertainment Weekly . December 4 , 2009 . Retrieved March 29 ,
2012 . ^ Jump up to : `` Rule Seven : Special Rules for the Animated Feature Film Award '' .
</item 10>

<item 11>
Academy Award for Best Animated Feature
The criticism of Best Animated Feature was particularly prominent at the 81st Academy Awards , in which WALL - E won the award but was not nominated for Best
Picture , despite receiving widespread acclaim from critics and audiences and being generally considered one of the best films of 2008 . This led to controversy
over whether the film was deliberately snubbed of the nomination by the Academy . Film critic Peter Travers commented that `` If there was ever a time where an
animated feature deserved to be nominated for Best Picture , it 's WALL - E . '' However , official Academy Award regulations state that any movie nominated for
this category can still be nominated for Best Picture . There have been complaints that the Best Animated Feature award is held in unfairly low regard by
Academy members with many members refusing to vote for films they consider mere children 's fare beneath them , or letting their own children see the films and
go with their opinions instead . The dominance of Disney and Pixar allegedly as a result of this bias is suggested to be injuring the credibility of the award .
</item 11>

<item 12>
Academy Award for Best Animated Feature
Inc. , Finding Nemo , The Incredibles , Cars , Ratatouille , WALL - E , Up , Toy Story 3 , Brave , Inside Out , Coco Disney 10 Lilo & Stitch , Treasure Planet ,
Brother Bear , Bolt , The Princess and the Frog , Wreck - It Ralph , Frozen , Big Hero 6 , Zootopia , Moana DreamWorks Animation 12 Shrek , Spirit : Stallion of
the Cimarron , Shrek 2 , Shark Tale , Wallace & Gromit : The Curse of the Were - Rabbit , Kung Fu Panda , How to Train Your Dragon , Kung Fu Panda 2 , Puss in
Boots , The Croods , How to Train Your Dragon 2 , The Boss Baby Studio Ghibli 6 Spirited Away , Howl 's Moving Castle , The Wind Rises , The Tale of the
Princess Kaguya , When Marnie Was There , The Red Turtle Aardman Wallace & Gromit : The Curse of the Were - Rabbit , The Pirates !
</item 12>

<item 13>
Academy Award for Best Animated Feature
This could be the producer , the director , or both . For the 76th Academy Awards in 2004 , only the director ( s ) of the film received the nomination . For
the 86th Academy Awards ten years later , this was amended to include one producer and up to two directors . Winners and nominations ( edit ) 2000s ( edit )
Year Film Nominees 2001 ( 74th ) Shrek Aron Warner Jimmy Neutron : Boy Genius Steve Oedekerk and John A. Davis Monsters , Inc . Pete Docter and John Lasseter
2002 ( 75th ) Spirited Away Hayao Miyazaki Ice Age Chris Wedge Lilo & Stitch Chris Sanders Spirit : Stallion of the Cimarron Jeffrey Katzenberg Treasure Planet
Ron Clements 2003 ( 76th ) Finding Nemo Andrew Stanton Brother Bear Aaron Blaise and Robert Walker The Triplets of Belleville Sylvain Chomet ( 77th ) The
Incredibles Brad Bird Shark Tale Bill Damaschke Shrek 2 Andrew Adamson 2005 ( 78th ) Wallace & Gromit : The Curse of the Were -
</item 13>

<item 14>
Academy Award for Best Animated Feature
Finding Nemo The Incredibles Cars Ratatouille WALL - E Up Toy Story 3 Brave Inside Out Coco Disney ( edit ) Bolt Wreck - It Ralph Frozen Big Hero 6 Zootopia
Moana DreamWorks Animation ( edit ) Shrek Shrek 2 Shark Tale Kung Fu Panda How to Train Your Dragon Kung Fu Panda 2 Puss in Boots The Croods How to Train Your
Dragon 2 The Boss Baby Nickelodeon ( edit ) Jimmy Neutron : Boy Genius Rango Blue Sky ( edit ) Ice Age Ferdinand Other films ( edit ) Monster House Happy Feet
Surf 's Up Despicable Me 2 Stop - motion nominees ( edit ) Aardman ( edit ) Wallace & Gromit : The Curse of the Were - Rabbit The Pirates ! Band of Misfits
Shaun the Sheep Movie Laika ( edit ) Coraline ParaNorman The Boxtrolls Kubo and the Two Strings Tim Burton ( edit ) Corpse Bride Frankenweenie Other films (
edit ) Fantastic Mr.
</item 14>

<item 15>
Academy Award for Best Animated Feature
Retrieved January 23 , 2018 . See also ( edit ) Lists of animated feature films BAFTA Award for Best Animated Film Annie Award for Best Animated Feature Academy
Award for Best Animated Short Film Golden Globe Award for Best Animated Feature Film Critics ' Choice Movie Award for Best Animated Feature Annie Award for Best
Animated Feature -- Independent List of animated feature films nominated for Academy Awards Producers Guild of America Award for Best Animated Motion Picture
Saturn Award for Best Animated Film External links ( edit ) Academy Awards Database -- AMPAS Academy Award WInning Feature Films at BCDB Best Animated Picture
Submissions for 2011 Oscars Academy Awards Academy of Motion Picture Arts and Sciences ( AMPAS ) Records Most wins per ceremony Oscar season Governors Awards
Nicholl Fellowships in Screenwriting Pre-show Awards of Merit Best Picture Director Actor Actress Supporting Actor Supporting Actress Adapted Screenplay
Original Screenplay Animated Feature Documentary Feature Foreign Language Film Animated Short Film Documentary Short Subject Live Action Short Film
Cinematography Costume Design Film Editing Makeup and Hairstyling Original Score Original Song Production Design Sound Editing Sound Mixing Visual Effects
Special awards Governors Awards Academy Honorary Award Irving G.
</item 15>

<item 16>
Coco (2017 film)
Story 3 ( 2010 ) Coco ( 2017 ) Frida Kahlo List of paintings Selected paintings Self - Portrait with Monkey ( 1938 ) The Suicide of Dorothy Hale ( 1938 ) What
the Water Gave Me ( 1938 ) The Two Fridas ( 1939 ) Self - Portrait with Thorn Necklace and Hummingbird ( 1940 ) The Wounded Table ( 1940 ) The Broken Column (
1944 ) The Wounded Deer ( 1946 ) The Love Embrace ( 1949 ) Works about Kahlo Frida Still Life Diego et Frida Frida ( film ) Frida : A Biography of Frida Kahlo
Frida ( opera ) Coco ( film ) ( supporting role ) Related articles Diego Rivera Frida Kahlo Museum Golden Globe Award for Best Animated Feature Film Cars --
John Lasseter ( 2006 ) Ratatouille -- Brad Bird ( 2007 ) WALL - E -- Andrew Stanton ( 2008 ) Up -- Pete Docter ( 2009 ) Toy Story 3 -- Lee Unkrich ( 2010 ) The
Adventures of Tintin -- Steven Spielberg ( 2011 ) Brave -- Mark Andrews and Brenda
</item 16>

<item 17>
Academy Award for Best Animated Feature
Academy award for Best animated Feature - wikipedia Academy award for Best animated Feature Jump to : navigation , search Academy Award for Best Animated
Feature Awarded for The best animated film with a running time of more than 40 minutes , a significant number of the major characters animated , and at least 75
percent of the picture 's running time including animation . Country United States Presented by Academy of Motion Picture Arts and Sciences ( AMPAS ) First
awarded 2001 ( for Shrek ) Currently held by Zootopia ( 2016 ) Website oscars.org The Academy Awards are given each year by the Academy of Motion Picture Arts
and Sciences ( AMPAS or the Academy ) for the best films and achievements of the previous year . The Academy Award for Best Animated Feature is given each year
for animated films . An animated feature is defined by the Academy as a film with a running time of more than 40 minutes in which characters ' performances are
created using a frame - by - frame technique , a significant number of the major characters are animated , and animation figures in no less than 75 percent of
the running time .
</item 17>

<item 18>
Academy Award for Best Animated Feature
( 82nd ) Up Pete Docter Coraline Henry Selick Fantastic Mr. Fox Wes Anderson The Princess and the Frog John Musker and Ron Clements The Secret of Kells Tomm
Moore 2010s ( edit ) Year Film Nominees ( 83rd ) Toy Story 3 Lee Unkrich How to Train Your Dragon Chris Sanders and Dean DeBlois The Illusionist Sylvain Chomet
2011 ( 84th ) Rango Gore Verbinski A Cat in Paris Alain Gagnol and Jean - Loup Felicioli Chico & Rita Fernando Trueba and Javier Mariscal Kung Fu Panda 2
Jennifer Yuh Nelson Puss in Boots Chris Miller 2012 ( 85th ) Brave Mark Andrews and Brenda Chapman Frankenweenie Tim Burton ParaNorman Sam Fell and Chris Butler
The Pirates ! Band of Misfits Peter Lord Wreck - It Ralph Rich Moore 2013 ( 86th ) Frozen Chris Buck , Jennifer Lee , and Peter Del Vecho The Croods Chris
Sanders , Kirk DeMicco , and Kristine Belson Despicable Me 2 Pierre Coffin , Chris Renaud ,
</item 18>

<item 19>
Academy Award for Best Animated Feature
Ron Clements , and Osnat Shurer My Life as a Zucchini Claude Barras and Max Karli The Red Turtle Michaël Dudok de Wit and Toshio Suzuki 2017 ( 90th ) The Boss
Baby Tom McGrath and Ramsey Ann Naito The Breadwinner Nora Twomey and Anthony Leo Coco Lee Unkrich and Darla K. Anderson Ferdinand Carlos Saldanha Loving
Vincent Dorota Kobiela , Hugh Welchman , and Ivan Mactaggart Multiple wins ( edit ) 2 wins Brad Bird Pete Docter Andrew Stanton 1 win Chris Buck Byron Howard
Hayao Miyazaki Rich Moore Lee Unkrich Chris Williams Multiple nominations ( edit ) 3 nominations Ron Clements Pete Docter Hayao Miyazaki Chris Sanders 2
nominations Brad Bird Chris Buck Tim Burton Sylvain Chomet Dean DeBlois Byron Howard Travis Knight John Lasseter Rich Moore Tomm Moore John Musker Yoshiaki
Nishimura Andrew Stanton Toshio Suzuki Lee Unkrich Chris Williams Studio breakdown ( edit ) Studio Wins Nominations Films Pixar 8 11 Monsters , Inc.
</item 19>

<item 20>
Academy Award for Best Animated Feature
2005 ( 78th ) Wallace & Gromit : The Curse of the Were - Rabbit Nick Park and Steve Box Howl 's Moving Castle Hayao Miyazaki Corpse Bride Mike Johnson and Tim
Burton 2006 ( 79th ) Happy Feet George Miller Cars John Lasseter Monster House Gil Kenan 2007 ( 80th ) Ratatouille Brad Bird Persepolis Marjane Satrapi and
Vincent Paronnaud Surf 's Up Ash Brannon and Chris Buck 2008 ( 81st ) WALL - E Andrew Stanton Bolt Chris Williams and Byron Howard Kung Fu Panda John Stevenson
and Mark Osborne 2009 ( 82nd ) Up Pete Docter Coraline Henry Selick Fantastic Mr.
</item 20>
=== END ITEM id=187f4da238d356dd ===

=== ITEM id=2ffe117b548efb86 ===
Gold sentences and facts:
Sentence 0: The provisions relating to the right to property were changed a number of times . The Forty - Fourth Amendment of 1978 deleted the right to property from the list of fundamental rights A new provision , Article 300 - A , was added to the constitution , which provided that `` no person shall be deprived of his property save by authority of law '' . Thus if a legislature makes a law depriving a person of his property , there would be no obligation on the part of the State to pay anything as compensation . The aggrieved person shall have no right to move the court under Article 32 . Thus , the right to property is no longer a fundamental right , though it is still a constitutional right . If the government appears to have acted unfairly , the action can be challenged in a court of law by aggrieved citizens .
  Fact 0.0: The provisions relating to the right to property were changed a number of times.
  Fact 0.1: The Forty-Fourth Amendment of 1978 deleted the right to property from the list of fundamental rights.
  Fact 0.2: A new provision, Article 300-A, was added to the constitution.
  Fact 0.3: Article 300-A provides that no person shall be deprived of his property save by authority of law.
  Fact 0.4: If a legislature makes a law depriving a person of his property, the State has no obligation to pay anything as compensation.
  Fact 0.5: An aggrieved person shall have no right to move the court under Article 32 in that case.
  Fact 0.6: The right to property is no longer a fundamental right.
  Fact 0.7: The right to property is still a constitutional right.
  Fact 0.8: If the government appears to have acted unfairly, the action can be challenged in a court of law by aggrieved citizens.

Retrieved items:
<item 1>
Fundamental rights in India
It is the principal foundation of all other rights and liberties , and guarantees the following : Equality before law : Article 14 of the constitution
guarantees that all people shall be equally protected by the laws of the country . It means that the State will treat people in the same circumstances alike .
This article also means that individuals , whether citizens of India or otherwise shall be treated differently if the circumstances are different . Social
equality and equal access to public areas : Article 15 of the constitution states that no person shall be discriminated on the basis of religion , race , caste
, sex or place of birth . Every person shall have equal access to public places like public parks , museums , wells , bathing ghats and temples etc . However ,
the State may make any special provision for women and children . Special provisions may be made for the advancements of any socially or educationally backward
class or scheduled castes or scheduled tribes . Equality in matters of public employment : Article 16 of the constitution lays down that the State can not
discriminate against anyone in the matters of employment . All citizens can apply for government jobs . There are some exceptions .
</item 1>

<item 2>
Fundamental rights in India
The right to constitutional remedies is present for enforcement of Fundamental Rights . The right to privacy is an intrinsic part of Article 21 that protects
life and liberty of the citizens . Fundamental rights for Indians have also been aimed at overturning the inequalities of pre-independence social practices .
Specifically , they have also been used to abolish untouchability and thus prohibit discrimination on the grounds of religion , race , caste , sex , or place of
birth . They also forbid trafficking of human beings and forced labour ( a crime ) . They also protect cultural and educational rights of religious and
linguistic minorities by allowing them to preserve their languages and also establish and administer their own education institutions . They are covered in Part
III ( Articles 12 to 35 ) of Indian constitution .
</item 2>

<item 3>
Fundamental rights in India
These fundamental rights help not only in protection but also the prevention of gross violations of human rights . They emphasise on the fundamental unity of
India by guaranteeing to all citizens the access and use of the same facilities , irrespective of background . Some fundamental rights apply for persons of any
nationality whereas others are available only to the citizens of India . The right to life and personal liberty is available to all people and so is the right
to freedom of religion . On the other hand , freedoms of speech and expression and freedom to reside and settle in any part of the country are reserved to
citizens alone , including non-resident Indian citizens . The right to equality in matters of public employment can not be conferred to overseas citizens of
India . Fundamental rights primarily protect individuals from any arbitrary state actions , but some rights are enforceable against individuals . For instance ,
the Constitution abolishes untouchability and also prohibits begar . These provisions act as a check both on state action as well as the action of private
individuals . However , these rights are not absolute or uncontrolled and are subject to reasonable restrictions as necessary for the protection of general
welfare . They can also be selectively curtailed .
</item 3>

<item 4>
Fundamental rights in India
The six fundamental rights recognised by the Indian constitution are the right to equality , right to freedom , right against exploitation , right to freedom of
religion , cultural and educational rights , right to constitutional remedies and right to privacy . The right to equality includes equality before law ,
prohibition of discrimination on grounds of religion , race , caste , gender or place of birth , and equality of opportunity in matters of employment ,
abolition of untouchability and abolition of titles . The right to freedom includes freedom of speech and expression , assembly , association or union or
cooperatives , movement , residence , and right to practice any profession or occupation , right to life and liberty , protection in respect to conviction in
offences and protection against arrest and detention in certain cases . The right against exploitation prohibits all forms of forced labour , child labour and
trafficking of human beings . The right to freedom of religion includes freedom of conscience and free profession , practice , and propagation of religion ,
freedom to manage religious affairs , freedom from certain taxes and freedom from religious instructions in certain educational institutes . Cultural and
educational rights preserve the right of any section of citizens to conserve their culture , language or script , and right of minorities to establish and
administer educational institutions of their choice .
</item 4>

<item 5>
Fundamental rights in India
Article 1 of Part 1 of the Indian constitution , defines India ( Bharat ) as union of states . In nutshell , India is its people not its land as enshrined in
its constitution . Since speedy trial is not the constitutional right of the citizens , the cases involving violations of fundamental rights take inordinate
time for resolution by the Supreme Court which is against the legal maxim ' justice delayed is justice denied ' . Amendments ( edit ) Changes to the fundamental
rights require a constitutional amendment , which has to be passed by a special majority of both houses of Parliament . This means that an amendment requires
the approval of two - thirds of the members present and voting . However , the number of members voting in support of the amendment shall not be less than the
simple majority of the total members of a house -- whether the Lok Sabha or Rajya Sabha . Fundamental rights not sacrosanct ( edit ) While deciding the
Golaknath case in February 1967 , Supreme Court ruled that the Parliament has no power to curtail the fundamental rights .
</item 5>

<item 6>
Fundamental rights in India
These include individual rights common to most liberal democracies , such as equality before law freedom of speech and expression , religious and cultural
freedom and peaceful assembly , freedom to practice religion , and the right to constitutional remedies for the protection of civil rights by means of writs
such as habeas corpus , Mandamus , Prohibition , Certiorari and Quo Warranto . Violation of these rights result in punishments as prescribed in the Indian Penal
Code or other special laws , subject to discretion of the judiciary . The Fundamental Rights are defined as basic human freedoms that every Indian citizen has
the right to enjoy for a proper and harmonious development of personality . These rights universally apply to all citizens , irrespective of race , place of
birth , religion , caste or gender . Though the rights conferred by the constitution other than fundamental rights are equally valid and their enforcement in
case of violation shall be secured from the judiciary in a time consuming legal process . However , in case of fundamental rights violation , Supreme court of
India can be approached directly for ultimate justice per Article 32 . The Rights have their origins in many sources , including England 's Bill of Rights , the
United States Bill of Rights and France 's Declaration of the Rights of Man .
</item 6>

<item 7>
Fundamental rights in India
They are covered in Part III ( Articles 12 to 35 ) of Indian constitution . Contents ( hide ) 1 Genesis 2 Significance and characteristics 3 Right to equality 4
Right to freedom 5 Right against exploitation 6 Right to freedom of religion 7 Right to life 8 Cultural and Educational rights 9 Right to constitutional
remedies 10 Right to Privacy 11 Critical analysis 12 Amendments 13 Fundamental rights not sacrosanct 13.1 Validity of Article 31B 13.2 Amendment to Article 31C
13.3 Right to property 13.4 Right to education 14 See also 15 References 16 Footnotes Genesis ( edit ) The development of constitutionally guaranteed
fundamental human rights in India was inspired by historical examples such as England 's Bill of Rights ( 1689 ) , the United States Bill of Rights ( approved
on 17 September 1787 , final ratification on 15 December 1791 ) and France 's Declaration of the Rights of Man ( created during the revolution of 1789 , and
ratified on 26 August 1789 ) .
</item 7>

<item 8>
Fundamental Rights are the basic rights and civil liberties guaranteed by Part III (Articles 12–35) of India’s Constitution. They enable all Indians to live as
citizens in peace and harmony. Related topics include the Union, State and Concurrent Lists, the basic structure doctrine, and the uniform civil code.
</item 8>

<item 9>
India’s Constitution protects equality, freedoms, life and liberty, religious freedom, cultural and educational rights, protection from exploitation, and
constitutional remedies; privacy is also mentioned. Equality bars discrimination and untouchability. Freedoms include speech, assembly, association, movement,
residence, and occupation, subject to reasonable restrictions. Life and liberty cannot be suspended; some freedoms may be restricted during emergencies. RTI
became a fundamental right under Article 19(1) in 2005. Articles 23–24
</item 9>

<item 10>
The references cover India’s fundamental rights, including the 86th Amendment and the right to education, privacy (Puttaswamy), and property’s removal from
fundamental-right status by the 44th Amendment. They also cite judicial review of Ninth Schedule laws, the Kesavananda Bharati case, court delays, child labour,
corruption perceptions, and protests. Related constitutional topics include Directive Principles, duties, federalism, government, Parliament, and the judiciary.
</item 10>

<item 11>
Fundamental rights in India
In 2007 , Supreme Court ruled that there could not be any blanket immunity from judicial review for the laws inserted in the Ninth Schedule . Apex court also
stated it shall examine laws included in the Ninth Schedule after 1973 for any incompatibility with the basic structure doctrine . Amendment to Article 31C (
edit ) Section 4 of the 42nd Amendment , had changed Article 31C of the constitution to accord precedence to the Directive Principles ( earlier applicable only
to clauses b & c of Article 39 ) over the fundamental rights of individuals . In Minerva Mills v. Union of India case , supreme court ruled that the amendment
to the Article 31C is not valid and ultra vires . Right to property ( edit ) The Constitution originally provided for the right to property under Articles 19
and 31 . Article 19 guaranteed to all citizens the right to acquire , hold and dispose of property . Article 31 provided that `` no person shall be deprived of
his property save by authority of law . '' It also provided that compensation would be paid to a person whose property has been taken for public purposes .
</item 11>

<item 12>
Fundamental rights in India
72 ∙ 73 ∙ 74 ∙ 75 ∙ 76 ∙ 77 ∙ 78 ∙ 79 ∙ 80 ∙ 81 ∙ 82 ∙ 83 ∙ 84 ∙ 85 ∙ 86 ∙ 87 ∙ 88 ∙ 89 ∙ 90 ∙ 91 ∙ 92 ∙ 93 ∙ 94 ∙ 95 ∙ 96 ∙ 97 ∙ 98 ∙ 99 ∙ 100 ∙ 101 Related
topics ( show ) Union List State List Concurrent List Basic structure doctrine Uniform civil code Fundamental Rights are the basic rights of the people and the
charter of rights contained in Part III ( Article 12 to 35 ) of Constitution of India . It guarantees civil liberties such that all Indians can lead their lives
in peace and harmony as citizens of India .
</item 12>

<item 13>
Fundamental rights in India
Jump up ^ Sovereign means possessing supreme or ultimate power . `` in modern democracies the people 's will is in theory sovereign '' synonyms : supreme ,
absolute , unlimited , unrestricted , unrestrained , unbounded , boundless , infinite , ultimate , total , unconditional , full , utter , paramount ; principal
, chief , dominant , predominant Jump up ^ `` What causes judicial delay ? Judgements diluting time frames in Code of Civil Procedure worsen the problem of
adjournments '' . Retrieved 13 September 2017 . Jump up ^ `` Paras 316 and 317 of Kesavananda Bharati v. State of Kerala , ( AIR 1973 SC 1461 ) '' . 1973 .
Retrieved 21 October 2016 . Jump up ^ `` IX Schedule laws open to review '' . 2007 . Retrieved 21 October 2017 . Jump up ^ 44th Amendment Act , 1978 . Jump up ^
Mahapatra , Dhananjay ( 28 February 2009 ) . `` Should right to property return ? '' . The Times of India . Retrieved 8 July 2010 .
</item 13>

<item 14>
Fundamental rights in India
The provisions relating to the right to property were changed a number of times . The Forty - Fourth Amendment of 1978 deleted the right to property from the
list of fundamental rights A new provision , Article 300 - A , was added to the constitution , which provided that `` no person shall be deprived of his
property save by authority of law '' . Thus if a legislature makes a law depriving a person of his property , there would be no obligation on the part of the
State to pay anything as compensation . The aggrieved person shall have no right to move the court under Article 32 . Thus , the right to property is no longer
a fundamental right , though it is still a constitutional right . If the government appears to have acted unfairly , the action can be challenged in a court of
law by aggrieved citizens . The liberalisation of the economy and the government 's initiative to set up special economic zones has led to many protests by
farmers and have led to calls for the reinstatement of the fundamental right to private property .
</item 14>

<item 15>
India’s Fundamental Rights protect equality and liberty. Article 14 guarantees equal protection of the laws, while allowing different treatment when
circumstances differ. Article 15 prohibits discrimination based on religion, race, caste, sex or birthplace and ensures equal access to public places; special
provisions may benefit women, children and disadvantaged groups. Article 16 provides equal opportunity in public employment, with exceptions for local-domicile
requirements, reservations, and religious-institution posts; the text notes OCI citizens are excluded. Article
</item 15>

<item 16>
Fundamental rights in India
. The Times of India . Retrieved 8 July 2010 . Jump up ^ `` Court rejects plea to make property a fundamental right '' . The Hindu . Chennai , India . 19
October 2010 . Jump up ^ `` Education is now a fundamental right of every child '' . Hindustan Times . 1 April 2010 . Archived from the original on 9 July 2010
. Retrieved 8 July 2010 . Footnotes ( edit ) Links to related articles ( hide ) Government of India Constitution Constitution Fundamental Rights , Directive
Principles and Fundamental Duties Federalism ( Union List State List Concurrent List ) Executive Union Government Prime Minister ( list ) Cabinet Ministers
President ( list ) Vice President ( list ) Civil Services All India Services ( IAS IFS / IFoS IPS ) Cabinet Secretary Secretaries ( Defence Finance Foreign Home
) State governments Chief Minister ( list ) Chief Secretary Governors ( list ) Legislative Parliament Lok Sabha ( Speaker ) Rajya Sabha ( Chairman ) Vidhan
Sabha Vidhan Parishad Leader of the Opposition Judiciary Supreme Court ( Chief Justice ) High Courts District Courts Retrieved from ``
https://en.wikipedia.org/w/index.
</item 16>

<item 17>
India’s Fundamental Rights (Part III, Articles 12–35) protect equality, liberty, life and privacy, religious freedom, protection from exploitation, minority
culture and education, and constitutional remedies. Articles 14–18 address equality; Article 19 protects six freedoms; Article 21 protects life and liberty;
Article 21A guarantees education for ages 6–14. Courts enforce rights through writs and public-interest litigation. Rights may face reasonable restrictions or
emergency limits. Parliament can amend them,
</item 17>

<item 18>
India is constitutionally defined as a union of states, with the text emphasizing that India is its people, not merely its territory. It says the lack of a
constitutional right to speedy trial can delay Supreme Court decisions on fundamental-rights violations. Amendments to fundamental rights require a special
majority in both houses: two-thirds of members present and voting, plus support from a majority of each house’s total membership. In the 1967 Golaknath case,
the Supreme Court ruled Parliament could not curtail fundamental
</item 18>

<item 19>
India’s Fundamental Rights are basic freedoms for all citizens, regardless of race, birthplace, religion, caste, or gender, supporting personal development.
They include equality before law; freedoms of speech, religion, culture, and peaceful assembly; and access to constitutional remedies through writs such as
habeas corpus and mandamus. Violations may incur legal penalties. Citizens can approach the Supreme Court directly under Article 32; other constitutional rights
generally require slower judicial processes. These rights draw on British, American,
</item 19>

<item 20>
India’s Fundamental Rights (Part III, Articles 12–35) protect liberty, equality, privacy under Article 21, and access to constitutional remedies. They combat
untouchability, discrimination, trafficking, and forced labour, and protect minority languages, scripts, and educational institutions. Some rights apply to
everyone; others are citizens-only. Rights may be reasonably restricted and can sometimes be curtailed; certain provisions also constrain private conduct.
Arrest safeguards include legal counsel and production before a magistrate within 24
</item 20>
=== END ITEM id=2ffe117b548efb86 ===
