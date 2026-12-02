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

This file has 4 items.

=== ITEM id=814fbc118928f636 ===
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
The text lists Windows/DOS commands for navigation, file and disk management, processes, registry, environment, contents, scripting, networking, maintenance,
boot, development, and help. Windows Defender is Microsoft’s built-in security software: initially a free antispyware product based on GIANT AntiSpyware, it
became generally available in 2006, gained antivirus protection in Windows 8, and is enabled by default unless third-party antivirus is installed. Features
include real-time and download scanning, periodic scans
</item 1>

<item 2>
Domain name
Use in web site hosting The domain name is a component of a uniform resource locator ( URL ) used to access web sites , for example : URL :
http://www.example.net/index.html Top - level domain : net Second - level domain : example Host name : www A domain name may point to multiple IP addresses to
provide server redundancy for the services offered , a feature that is used to manage the traffic of large , popular web sites . Web hosting services , on the
other hand , run servers that are typically assigned only one or a few addresses while serving websites for many domains , a technique referred to as virtual
web hosting . Such IP address overloading requires that each request identifies the domain name being referenced , for instance by using the HTTP request header
field Host : , or Server Name Indication . Abuse and regulation Critics often claim abuse of administrative power over domain names . Particularly noteworthy
was the VeriSign Site Finder system which redirected all unregistered . com and . net domains to a VeriSign webpage .
</item 2>

<item 3>
hosts (file)
It is a common part of an operating system 's Internet Protocol ( IP ) implementation , and serves the function of translating human - friendly hostnames into
numeric protocol addresses , called IP addresses , that identify and locate a host in an IP network . In some operating systems , the contents of the hosts file
is used preferentially to other name resolution methods , such as the Domain Name System ( DNS ) , but many systems implement name service switches , e.g. ,
nsswitch. conf for Linux and Unix , to provide customization . Unlike remote DNS resolvers , the hosts file is under the direct control of the local computer 's
administrator . File content ( edit ) This section needs additional citations for verification . Please help improve this article by adding citations to
reliable sources . Unsourced material may be challenged and removed . ( April 2017 ) ( Learn how and when to remove this template message ) The hosts file
contains lines of text consisting of an IP address in the first text field followed by one or more host names . Each field is separated by white space -- tabs
are often preferred for historical reasons , but spaces are also used .
</item 3>

<item 4>
The hosts file is a plain-text operating-system file that maps hostnames to IP addresses, offering locally controlled name resolution alongside or instead of
DNS. Entries list an IP address followed by one or more names; comments begin with #. Its location varies by operating system (commonly /etc/hosts on Unix-like
systems and Windows’ System32\drivers\etc directory). Originating in manually maintained ARPANET host lists, it was superseded for network-wide resolution by
DNS. Today it can configure
</item 4>

<item 5>
hosts (file)
TXT Plan 9 / lib / ndb / hosts BeOS / boot / beos / etc / hosts Haiku / boot / common / settings / network / hosts OpenVMS UCX UCX $ HOST TCPware TCPIP $ HOST
RISC OS 3.7 , 5 ! Boot. Resources. ! Internet. files. Hosts later boot sequence ! Boot. Choices. Hardware. Disabled. Internet. Files. Hosts History ( edit ) The
ARPANET , the predecessor of the Internet , had no distributed host name database . Each network node maintained its own map of the network nodes as needed and
assigned them names that were memorable to the users of the system . There was no method for ensuring that all references to a given node in a network were
using the same name , nor was there a way to read the hosts file of another computer to automatically obtain a copy . The small size of the ARPANET kept the
administrative overhead small to maintain an accurate hosts file . Network nodes typically had one address and could have many names .
</item 5>

<item 6>
hosts (file)
Hosts ( file ) - wikipedia Hosts ( file ) Jump to : navigation , search For other uses , see Host ( disambiguation ) . The computer file hosts is an operating
system file that maps hostnames to IP addresses . It is a plain text file . Originally a file named HOSTS. TXT was manually maintained and made available via
file sharing by Stanford Research Institute for the ARPANET membership , containing the hostnames and address of hosts as contributed for inclusion by member
organizations . The Domain Name System , first described in 1983 and implemented in 1984 , automated the publication process and provided instantaneous and
dynamic hostname resolution in the rapidly growing network . In modern operating systems , the hosts file remains an alternative name resolution mechanism ,
configurable often as part of facilities such as the Name Service Switch as either the primary method or as a fallback method . Contents ( hide ) 1 Purpose 2
File content 3 Location in the file system 4 History 5 Extended applications 6 Security issues 7 See also 8 References 9 External links Purpose ( edit ) The
hosts file is one of several system facilities that assists in addressing network nodes in a computer network .
</item 6>

<item 7>
hosts (file)
Retrieved November 30 , 2012 . Jump up ^ RISC OS 6.14 Jump up ^ `` Remove Trojan. Qhosts -- Symantec '' . Retrieved May 16 , 2010 . External links ( edit )
Windows TCP / IP in Windows 2000 Professional Microsoft TCP / IP Host Name Resolution Order Blocking Unwanted Connections with a Hosts File ( Creative Commons
License ) Solution if Windows stops you from modifying the Hosts file or the Lmhosts file in Windows Vista / 7 / 8 Beginners Guide on Editing Hosts File List of
Microsoft related domains that Windows wo n't redirect Mac How to block unwanted domains with a HOSTS file on Mac OS X 10.2 or later `` Gas Mask '' - Hosts file
manager for Mac OS X Linux Block unwanted advertisements with / etc / hosts file on Linux Retrieved from `` https://en.wikipedia.org/w/index.
</item 7>

<item 8>
Windows Defender
Penton . Retrieved May 9 , 2015 . Jump up ^ `` Error message when you start a Windows Vista - based computer : ' Windows has blocked some startup programs ' ''
. Support . Microsoft . September 23 , 2011 . Archived from the original on April 7 , 2015 . Retrieved April 26 , 2017 . Jump up ^ Microsoft Standalone System
Sweeper Jump up ^ `` Windows Defender Offline '' . Microsoft.com . Microsoft . Retrieved 1 January 2012 . Jump up ^ `` Help protect my PC with Windows Defender
Offline '' Microsoft . Accessed 4 October 2016 Jump up ^ Anthony , Sebastian ( 9 May 2017 ) . `` Massive vulnerability in Windows Defender leaves most Windows
PCs vulnerable '' . Ars Technica . Condé Nast . Jump up ^ `` Microsoft Security Advisory 4022344 '' . TechNet . Microsoft . 8 May 2017 . External links ( edit )
Microsoft Security Portal ( hide ) Microsoft security products Numbers in brackets are the years of the initial release of the product . For Windows Windows
Firewall ( 2001 ) Baseline
</item 8>

<item 9>
hosts (file)
History of BIND . Retrieved 2017 - 07 - 01 . Jump up ^ `` Cisco Networking Academy Program : First - Year Companion Guide '' , Cisco Systems , Inc. , 2002 ( 2nd
Edition ) , page 676 , ISBN 1 - 58713 - 025 - 4 Jump up ^ `` Linux Network Administrators Guide : Writing hosts and networks files '' . Retrieved May 16 , 2010
. Jump up ^ `` Hosts File '' . Retrieved August 10 , 2011 . Jump up ^ `` Microsoft KB Q314053 : TCP / IP and NBT configuration parameters for Windows XP '' .
Retrieved August 28 , 2010 . Jump up ^ `` Microsoft KB 972034 Revision 2.0 : default hosts files '' . Retrieved August 28 , 2010 . ^ Jump up to : `` Mac OS X :
How to Add Hosts to Local Hosts File '' . Retrieved August 28 , 2010 . ^ Jump up to : `` The Haiku / BeOS Tip Server '' . Retrieved November 30 , 2012 .
</item 9>

<item 10>
hosts (file)
It is usually named hosts , without an extension . Operating System Version ( s ) Location Unix , Unix - like , POSIX / etc / hosts Microsoft Windows 3.1 %
WinDir % \ HOSTS 95 , 98 , ME % WinDir % \ hosts NT , 2000 , XP , 2003 , Vista , 2008 , 7 , 2012 , 8 , 10 % SystemRoot % \ System32 \ drivers \ etc \ hosts
Windows Mobile , Windows Phone Registry key under HKEY_LOCAL_MACHINE \ Comm \ Tcpip \ Hosts Apple Macintosh 9 and earlier Preferences or System folder Mac OS X
10.0 -- 10.1.
</item 10>

<item 11>
hosts (file)
Network nodes typically had one address and could have many names . As local area TCP / IP computer networks gained popularity , however , the maintenance of
hosts files became a larger burden on system administrators as networks and network nodes were being added to the system with increasing frequency .
Standardization efforts , such as the format specification of the file HOSTS. TXT in RFC 952 , and distribution protocols , e.g. , the hostname server described
in RFC 953 , helped with these problems , but the centralized and monolithic nature of hosts files eventually necessitated the creation of the distributed
Domain Name System ( DNS ) . On some old systems a file named networks is present that has similar to hosts file functions containing names of networks .
Extended applications ( edit ) In its function of resolving host names , the hosts file may be used to define any hostname or domain name for use in the local
system . Redirecting local domains Some web service and intranet developers and administrators define locally defined domains in a LAN for various purposes ,
such as accessing the company 's internal resources or to test local websites in development .
</item 11>

<item 12>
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
</item 12>

<item 13>
hosts (file)
5 ( Added through NetInfo or niload ) Mac OS X 10.2 and newer / etc / hosts ( a symbolic link to / private / etc / hosts ) Novell NetWare SYS : etc \ hosts OS /
2 & eComStation `` bootdrive '' : \ mptn \ etc \ Symbian Symbian OS 6.1 -- 9.0 C : \ system \ data \ hosts Symbian OS 9.1 + C : \ private \ 10000882 \ hosts
MorphOS NetStack ENVARC : sys / net / hosts AmigaOS < 4 AmiTCP : db / hosts DEVS : Internet / hosts AROS ENVARC : AROSTCP / db / hosts Android / etc / hosts ( a
symbolic link to / system / etc / hosts ) iOS iOS 2.0 and newer / etc / hosts ( a symbolic link to / private / etc / hosts ) TOPS - 20 < SYSTEM > HOSTS.
</item 13>

<item 14>
hosts (file)
Comment lines may be included ; they are indicated by an octothorpe ( # ) in the first position of such lines . Entirely blank lines in the file are ignored .
For example , a typical hosts file may contain the following : 127.0. 0.1 localhost loopback : : 1 localhost This example only contains entries for the loopback
addresses of the system and their host names , a typical default content of the hosts file . The example illustrates that an IP address may have multiple host
names ( localhost and loopback ) , and that a host name may be mapped to both IPv4 and IPv6 IP addresses , as shown on the first and second lines respectively .
Location in the file system ( edit ) The location of the hosts file in the file system hierarchy varies by operating system . It is usually named hosts ,
without an extension .
</item 14>

<item 15>
Windows Defender
Resource Manager Hyper - V Server Core Architecture Architecture of Windows NT Startup process NT Vista CSRSS Desktop Window Manager Portable Executable EXE DLL
Enhanced Write Filter Graphics Device Interface hal. dll I / O request packet Imaging Format Kernel Transaction Manager Library files Logical Disk Manager LSASS
MinWin NTLDR Ntoskrnl. exe Object Manager Open XML Paper Specification Registry Resource Protection Security Account Manager Server Message Block Shadow Copy
SMSS System Idle Process USER WHEA Win32 console Winlogon WinUSB Security Security and Maintenance BitLocker Data Execution Prevention Family Safety Kernel
Patch Protection Mandatory Integrity Control Protected Media Path User Account Control User Interface Privilege Isolation Windows Defender Windows Firewall
Compatibility COMMAND.COM Virtual DOS machine Windows on Windows WoW64 Windows Subsystem for Linux API Active Scripting WSH VBScript JScript COM ActiveX ActiveX
Document COM Structured storage DCOM OLE OLE Automation Transaction Server DirectX .
</item 15>

<item 16>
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
</item 16>

<item 17>
The excerpt contains metadata for two Wikipedia articles: “Address Resolution Protocol” (categorized under Windows commands and Internet Standards), last edited
April 18, 2018; and “hosts (file)” (categorized under DNS and configuration files), last edited April 1, 2018. It also lists language links and Wikipedia
licensing/site information.
</item 17>

<item 18>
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
</item 18>

<item 19>
Address Resolution Protocol
COM Command Prompt Windows PowerShell Recovery Console File system navigation cd ( chdir ) dir popd pushd tree File management attrib cacls cipher compact copy
del ( erase ) deltree expand icacls makecab md ( mkdir ) move rd ( rmdir ) recover ren ( rename ) replace rmdir robocopy xcopy Disk management chkdsk convert
defrag diskcomp diskcopy diskpart fdisk format label subst scandisk sys vol vssadmin Processes exit kill powercfg runas sc shutdown start taskkill tasklist
Registry assoc ftype reg regini regsvr32 User environment date mode path set setx time title ver whoami File contents comp edlin fc find findstr print type
Scripting choice clip cscript doskey echo for goto if more pause prompt rem Networking arp getmac hostname ipconfig net use netsh netstat nslookup PathPing ping
route tracert Maintenance and care driverquery msiexec ntbackup sfc systeminfo w32tm WBAdmin winsat wmic Boot management bcdedit bootcfg fixboot fixmbr Software
development debug exe2bin QBasic Miscellaneous cls help List of DOS commands Environment variables Retrieved from `` https://en.wikipedia.org/w/index.
</item 19>

<item 20>
hosts (file)
wikipedia.org/w/index.php?title=Hosts_(file)&oldid=833616207 '' Categories : Domain name system Configuration files Hidden categories : Articles needing
additional references from April 2017 All articles needing additional references Pages using RFC magic links Talk Contents About Wikipedia Català Deutsch
Ελληνικά Español فارسی Français 한국어 עברית Lumbaart Magyar 日本 語 Polski Português Русский Svenska தமிழ் Türkçe Українська 吴语 中文 12 more Edit links This page was
last edited on 1 April 2018 , at 16 : 33 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using
this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 20>
=== END ITEM id=814fbc118928f636 ===

=== ITEM id=d9c461c0ed862dd5 ===
Gold sentences and facts:
Sentence 0: Bernard Malamud (April 26, 1914 – March 18, 1986) was an American novelist and short story writer.
  Fact 0.0: Bernard Malamud was born on April 26, 1914.
  Fact 0.1: Bernard Malamud died on March 18, 1986.
  Fact 0.2: Bernard Malamud was an American novelist.
  Fact 0.3: Bernard Malamud was an American short story writer.
Sentence 1: Lois McMaster Bujold ( ; born November 2, 1949) is an American speculative fiction writer.
  Fact 1.0: Lois McMaster Bujold was born on November 2, 1949.
  Fact 1.1: Lois McMaster Bujold is an American speculative fiction writer.

Retrieved items:
<item 1>
Passage (Bujold novel)
Passage is a novel by American writer Lois McMaster Bujold, published in 2008.

 It is the third in the tetralogy "The Sharing Knife".
</item 1>

<item 2>
Shards of Honor
Shards of Honor is an English language science fiction novel by Lois McMaster Bujold, first published in June 1986.

 It is a part of the Vorkosigan Saga, and is the first full-length novel in publication order.

 "Shards of Honor" is paired with Bujold's 1991 "Barrayar" in the omnibus "Cordelia's Honor" (1996).
</item 2>

<item 3>
Lucrezia Borgia (play)
Lucrezia Borgia (French: "Lucrèce Borgia" ) is an 1833 play by the French writer Victor Hugo.

 It is a historical work portraying the Renaissance-era Italian aristocrat Lucrezia Borgia.

 The play (along with "Angelo, Tyrant of Padua") is believed to have been a major influence on Oscar Wilde's "The Duchess of Padua" (1891).
</item 3>

<item 4>
Horizon (novel)
Horizon is a fantasy novel by American writer Lois McMaster Bujold.

 It is the fourth in the tetralogy "The Sharing Knife".
</item 4>

<item 5>
Somerset Maugham Award
The Somerset Maugham Award is a British literary prize given each May by the Society of Authors.

 It is awarded to the best writer or writers of a book published in the past year who is under the age of 35.

 The prize was instituted in 1947 by William Somerset Maugham and thus bears his name.

 The award is to be spent on foreign travel.

 The total fund for each year is £12,000.
</item 5>

<item 6>
Stanley Bing
Stanley Bing is the pen name of Gil Schwartz (born May 20, 1951 in New York, NY), a business humorist and novelist.

 He has written a column for "Fortune" magazine for more than twenty years, after having spent a decade at "Esquire".

 He is the author of thirteen books including "What Would Machiavelli Do?"

 and "The Curriculum", a satirical textbook for a business school that also offers lessons on the Web.

 Schwartz is the senior executive vice president of corporate communications and Chief Communications Officer for CBS.
</item 6>

<item 7>
Gentleman Jole and the Red Queen
Gentleman Jole and the Red Queen is a science fiction novel by Lois McMaster Bujold.

 It is an installment in Bujold's Vorkosigan Saga.

 Bujold has described it as "not a war story.

 It is about grownups."
</item 7>

<item 8>
Robert Calder (writer)
Robert Lorin Calder, a Canadian writer and professor, won the Governor General's Award for English-language non-fiction in 1989 for his "Willie: The Life of W.
Somerset Maugham", a biography based on extensive archival work and interviews with surviving associates of Maugham, in particular Alan Searle.

 Unlike Ted Morgan, who had obtained permission from Maugham's executors to publish from Maugham's letters in his biography (1980), Calder was refused
permission to do so by the Royal Literary Fund and had to rely on paraphrase in referencing Maugham's unpublished correspondence.
</item 8>

<item 9>
Brothers in Arms (Bujold novel)
Brothers in Arms is a science fiction novel by American writer Lois McMaster Bujold, part of the Vorkosigan Saga.

 It was the fifth book published in the series, and is the twelfth story, including novellas, in the internal chronology of the series.

 "Brothers in Arms" was first published by Baen Books in January 1989, and is included in the 2002 omnibus "Miles Errant".
</item 9>

<item 10>
Alice Munro
Alice Ann Munro ( , "née" Laidlaw ; born 10 July 1931) is a Canadian short story writer and Nobel Prize winner.

 Munro's work has been described as having revolutionized the architecture of short stories, especially in its tendency to move forward and backward in time.

 Her stories have been said to "embed more than announce, reveal more than parade."
</item 10>

<item 11>
Lucy Maud Montgomery
Lucy Maud Montgomery {'1': ", '2': ", '3': ", '4': "} (November 30, 1874 – April 24, 1942) published as L.M. Montgomery, was a Canadian author best known for a
series of novels beginning in 1908 with "Anne of Green Gables".

 The book was an immediate success.

 The central character, Anne Shirley, an orphaned girl, made Montgomery famous in her lifetime and gave her an international following.
</item 11>

<item 12>
Cryoburn
Cryoburn is a science fiction novel by Lois McMaster Bujold, first published in October 2010.

 Part of the Vorkosigan Saga, it was nominated for the Hugo Award for Best Novel in 2011, as Bujold's ninth Best Novel nomination.

 Also in 2011, it was one of the top five finishers in the poll for the Locus Award for Best Science Fiction Novel.
</item 12>

<item 13>
Lois McMaster Bujold
Lois McMaster Bujold ( ; born November 2, 1949) is an American speculative fiction writer.

 She is one of the most acclaimed writers in her field, having won the Hugo Award for best novel four times, matching Robert A. Heinlein's record, not counting
his Retro Hugo.

 Her novella "The Mountains of Mourning" won both the Hugo Award and Nebula Award.

 In the fantasy genre, "The Curse of Chalion" won the Mythopoeic Award for Adult Literature and was nominated for the 2002 World Fantasy Award for best novel,
and both her fourth Hugo Award and second Nebula Award were for "Paladin of Souls".

 In 2011 she was awarded the Skylark Award.

 In 2013 she was awarded the Forry Award.

 In 2017 she won a Hugo Award for Best Series, for the Vorkosigan Saga.
</item 13>

<item 14>
W. Somerset Maugham
William Somerset Maugham CH ( ; 25 January 1874 – 16 December 1965), better known as W. Somerset Maugham, was a British playwright, novelist and short story
writer.

 He was among the most popular writers of his era and reputedly the highest-paid author during the 1930s.
</item 14>

<item 15>
Ethan of Athos
Ethan of Athos is a 1986 science fiction novel by American author Lois McMaster Bujold.

 The title character is Dr. Ethan Urquhart, Chief of Biology at the Severin District Reproduction Centre on the planet Athos, who is sent to find out what
happened to a shipment of vital ovarian tissue cultures.

 Set in the fictional universe of Bujold's Vorkosigan Saga, the novel mentions but does not feature her usual protagonist Miles Vorkosigan.

 To date, Bujold has never revisited the settings of Athos or Kline Station in her many subsequent novels, but the events of "Ethan of Athos" are later referred
to indirectly in the novels "Borders of Infinity" (1989) and "Cetaganda" (1995).
</item 15>

<item 16>
Bernard Malamud
Bernard Malamud (April 26, 1914 – March 18, 1986) was an American novelist and short story writer.

 Along with Saul Bellow and Philip Roth, he was one of the best known American Jewish authors of the 20th century.

 His baseball novel, "The Natural", was adapted into a 1984 film starring Robert Redford.

 His 1966 novel "The Fixer" (also filmed), about antisemitism in Tsarist Russia, won both the National Book Award and the Pulitzer Prize.
</item 16>

<item 17>
Michael Moorcock
Michael John Moorcock (born 18 December 1939) is an English writer, primarily of science fiction and fantasy, who has also published literary novels.

 He is best known for his novels about the character Elric of Melniboné, a seminal influence on the field of fantasy in the 1960s and 1970s.
</item 17>

<item 18>
Stephen R. Donaldson
Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant",
his ten-novel fantasy series.

 His work is characterized by psychological complexity, conceptual abstractness, moral bleakness, and the use of an arcane vocabulary, and has attracted
critical praise for its "imagination, vivid characterizations, and fast pace".

 He earned his bachelor's degree from The College of Wooster and a Master's degree from Kent State University.

 He currently resides in New Mexico.
</item 18>

<item 19>
Anatoly Maltsev
Anatoly Ivanovich Maltsev (also: Malcev, Mal'cev; Russian: Анато́лий Ива́нович Ма́льцев; 27 November N.S./14 November O.S. 1909, Moscow Governorate – 7 June
1967, Novosibirsk) was born in Misheronsky, near Moscow, and died in Novosibirsk, USSR.

 He was a mathematician noted for his work on the decidability of various algebraic groups. Malcev algebras (generalisations of Lie algebras) are named after
him.
</item 19>

<item 20>
Barrayar
Barrayar is a science fiction novel by Lois McMaster Bujold.

 It was first published as four installments in "Analog" in July–October 1991, and then published in book form by Baen Books in October 1991.

 "Barrayar" won both the Hugo Award for Best Novel and the Locus Award for Best Science Fiction Novel in 1992.

 It is a part of the Vorkosigan Saga, and is the seventh full-length novel of the series, in publication order.

 "Barrayar" is a direct sequel to Bujold's first novel, "Shards of Honor" (1986), and the two are paired in the 1996 omnibus "Cordelia's Honor".
</item 20>
=== END ITEM id=d9c461c0ed862dd5 ===

=== ITEM id=da1708544564e72a ===
Gold sentences and facts:
Sentence 0: MiMA, which stands for "Middle of Manhattan", is a mixed-use building located at 450 West 42nd Street between Dyer and 10th Avenues in the Hell's Kitchen neighborhood of Manhattan, New York City.
  Fact 0.0: MiMA stands for 'Middle of Manhattan'.
  Fact 0.1: MiMA is a mixed-use building.
  Fact 0.2: MiMA is located at 450 West 42nd Street.
  Fact 0.3: MiMA is located between Dyer and 10th Avenues.
  Fact 0.4: MiMA is located in the Hell's Kitchen neighborhood of Manhattan, New York City.
Sentence 1:  Ground was broken in 2007 and topping out occurred in early August 2010.
  Fact 1.0: Ground was broken on MiMA in 2007.
  Fact 1.1: Topping out of MiMA occurred in early August 2010.
Sentence 2:  It was designed by the Miami-based architecture firm of Arquitectonica, and has 43 floors of luxury rentals on floors 7 to 50, twelve floors of condominiums on floors 51 to 63, and a Yotel hotel on the lower levels.
  Fact 2.0: MiMA was designed by the Miami-based architecture firm of Arquitectonica.
  Fact 2.1: MiMA has 43 floors of luxury rentals on floors 7 to 50.
  Fact 2.2: MiMA has twelve floors of condominiums on floors 51 to 63.
  Fact 2.3: MiMA has a Yotel hotel on the lower levels.
Sentence 3:  The building's height is 204 meters (670 feet).
  Fact 3.0: The height of MiMA is 204 meters (670 feet).
Sentence 4: 270 Park Avenue (also known as the JPMorgan Chase Tower and formerly the Union Carbide Building) is a high-rise office building located in Midtown Manhattan, New York City.
  Fact 4.0: 270 Park Avenue is also known as the JPMorgan Chase Tower.
  Fact 4.1: 270 Park Avenue was formerly known as the Union Carbide Building.
  Fact 4.2: 270 Park Avenue is a high-rise office building.
  Fact 4.3: 270 Park Avenue is located in Midtown Manhattan, New York City.

Retrieved items:
<item 1>
Woolworth Building
The Woolworth Building, at 233 Broadway, Manhattan, New York City, designed by architect Cass Gilbert and constructed between 1910 and 1912, is an early US
skyscraper.

 The original site for the building was purchased by F. W. Woolworth and his real estate agent Edward J. Hogan by April 15, 1910, from the Trenor Luther Park
Estate and other owners for $1.65 million.

 By January 18, 1911, Woolworth and Hogan had acquired the final site for the project, totaling $4.5 million.

 More than a century after its construction, it remains, at 241.4 m , one of the 100 tallest buildings in the United States as well as one of the 30 tallest
buildings in New York City.

 It has been a National Historic Landmark since 1966, and a New York City landmark since 1983.
</item 1>

<item 2>
90 West Street
90 West Street (alternatively West Street Building) is a building in Lower Manhattan, New York City.

 It was designed by architect Cass Gilbert and structural engineer Gunvald Aus for the West Street Improvement Corporation.

 When completed in 1907, the building's Gothic styling and ornamentation served to emphasize its 23-story height, and foreshadowed Gilbert's later work on the
Woolworth Building.

 Originally built as an office building, the main tenant was the Delaware, Lackawanna and Western Railroad and the top floor was occupied by Garret's
Restaurant, which advertised itself as the "world's highest restaurant".
</item 2>

<item 3>
270 Park Avenue
270 Park Avenue (also known as the JPMorgan Chase Tower and formerly the Union Carbide Building) is a high-rise office building located in Midtown Manhattan,
New York City.

 It was designed by Natalie de Blois for Skidmore, Owings & Merrill.
</item 3>

<item 4>
655 Park Avenue
655 Park Avenue is a Georgian-style co-op residential building on Manhattan's Upper East Side, located on Park Avenue between 67th Street and 68th Street,
adjacent to the Park Avenue Armory.

 It was developed in 1924 by Dwight P. Robinson & Company.

 The building at 655 Park Avenue was designed by architects James Edwin Ruthven Carpenter, Jr., often referred to by the initials "J.E.R. Carpenter", and Mott
B. Schmidt.

 Carpenter is considered the leading architect for luxury residential high-rise buildings in New York City in the early 1900s, while Schmidt is known for his
buildings in the American Georgian Classical style, including Sutton Place and houses for New York City's society figures and business elite.
</item 4>

<item 5>
Transportation Building
The Transportation Building is a 44-story office building located at 225 Broadway on the corner of Barclay Street in the Civic Center neighborhood of Lower
Manhattan in New York City.

 It also carries the address 2-4 Barclay Street.

 It was built in 1927 and was designed by the architecture firm of York & Sawyer, in the Renaissance Revival style, using setbacks common to skyscrapers built
after the adoption of the 1916 Zoning Resolution.

 It sits across Barclay Street from the Woolworth Building.
</item 5>

<item 6>
888 7th Avenue
888 7th Avenue is a 628 ft (191m) tall modern-style office skyscraper in Midtown Manhattan which was completed in 1969 and has 46 floors.

 Emery Roth & Sons designed the building, which is tied with Central Park Place for the 65th tallest building in New York City.

 It currently carries the Vornado Realty Trust corporate headquarters.

 Previously known as the Arlen Building, its namesake being the company responsible for its construction, Arlen Realty & Development Corporation.

 The Red Eye Grill is located in the building at street level.
</item 6>

<item 7>
Americana Manhasset
International fashion designer labels and luxury goods companies—Hermes, Dior, Cartier, Bottega Veneta, Chanel, Fendi, Gucci, Louis Vuitton, MaxMara, Celine,
Tiffany & Co., and Prada—maintain a total of more than 60 retail stores and restaurants on a 220000 sqft site surrounded by gardens designed by Oheme van
Sweden.

 Peter Marino is Americana Manhasset's master architect.
</item 7>

<item 8>
Hotel Kenmore Hall
Hotel Kenmore Hall is a 22-story single room occupancy hotel located at 145 East 23rd Street in the Gramercy section of Manhattan, designed by architect Maurice
Deutsch and constructed in 1927.

 Author Nathanael West lived and worked at the hotel as a night manager in the early years after the hotel opened; one of West's real-life experiences at the
hotel inspired the incident between Romola Martin and Homer Simpson that would later appear in "The Day of the Locust" (1939).

 West allowed friends like Edmund Wilson, Erskine Caldwell, S. J. Perelman and Maxwell Bodenheim free room and meals.

 Dashiell Hammett finished "The Maltese Falcon" here
</item 8>

<item 9>
200 West Street
200 West Street is the global headquarters of the Goldman Sachs investment banking firm.

 The building is a 749 ft , 44-story building located on West Street, between Vesey and Murray Streets in Lower Manhattan.

 It is adjacent to the World Financial Center and the Conrad Hotel, the Verizon Building to the east across West Street, and diagonally opposite the World Trade
Center.

 It is the only office building in Battery Park City north of the World Financial Center.
</item 9>

<item 10>
New Roc City
New Roc City, also known as New Rochelle Center, is an entertainment, retail and residential complex in the Downtown section of the city of New Rochelle in
Westchester County, New York.

 It is located at 33 LeCount Place, between Main Street North and Main Street South.

 The center was built on the site of the former New Rochelle Mall which closed in 1992.
</item 10>

<item 11>
MiMA (building)
MiMA, which stands for "Middle of Manhattan", is a mixed-use building located at 450 West 42nd Street between Dyer and 10th Avenues in the Hell's Kitchen
neighborhood of Manhattan, New York City.

 Ground was broken in 2007 and topping out occurred in early August 2010.

 It was designed by the Miami-based architecture firm of Arquitectonica, and has 43 floors of luxury rentals on floors 7 to 50, twelve floors of condominiums on
floors 51 to 63, and a Yotel hotel on the lower levels.

 The building's height is 204 meters (670 feet).
</item 11>

<item 12>
Random House Tower
The Random House Tower, also known as the Park Imperial Apartments, is a 52-story mixed-use tower in New York City, United States, that is used as the
headquarters of book publisher Random House and a luxury apartment complex.

 The book publisher entrance is on Broadway and goes up to 27 floors, while the apartment complex entrance is on West 56th Street.
</item 12>

<item 13>
The entries cover notable U.S. buildings, districts, businesses, and people. New York features prominently: office towers such as 888 Seventh Avenue, 245 Park
Avenue, 383 and 270 Madison/Park Avenue, and Goldman Sachs’ 200 West Street; landmarks including the Woolworth Building and 90 West Street; and residential or
mixed-use towers such as MiMA and Random House Tower. Other topics include historic theaters, retail and media companies, transportation firms, and real-estate
developer
</item 13>

<item 14>
1 New York Plaza
1 New York Plaza is an office building in New York City's Financial District, built in 1969 at the intersection of South and Whitehall Streets.

 It is the southernmost of all Manhattan skyscrapers.
</item 14>

<item 15>
383 Madison Avenue
383 Madison Avenue is an office building owned and occupied by JP Morgan Chase in New York City on a full block bound by Madison Avenue and Vanderbilt Avenue
between East 46th and 47th Streets.

 Formerly known as the Bear Stearns Building, it housed the world headquarters of the now-defunct Bear Stearns from the building's completion until Bear's
collapse and sale to JPMorgan Chase in 2008.

 The building now houses the New York offices for J.P. Morgan's investment banking division, which formerly occupied 277 Park Avenue.

 Both 383 Madison and 277 Park are adjacent to JPMorgan Chase's world headquarters at 270 Park Avenue.
</item 15>

<item 16>
Rubin Schron
Other buildings he owns include the Monterey, a 521-unit rental multifamily building on Manhattan's Upper East Side; over the decades, Schron has also amassed a
portfolio of Mitchell-Lama apartment buildings whose values have been skyrocketing to record values, after reverting to market rates when government subsidies
expired.

 In 2007, he sold nearly 4,000 units of former Mitchell-Lama properties in five complexes in Harlem and on Roosevelt Island for $940 million.

 Schron, who practices Orthodox Judaism, has eight children and 50 grandchildren.

 He and his family have lived in the same single-family home in Brooklyn for many decades.
</item 16>

<item 17>
245 Park Avenue
245 Park Avenue (formerly American Tobacco Company Building, American Brands Building and Bear Stearns Building) is a 648-ft (198 m) tall skyscraper in New York
City, New York.

 It was completed in 1967 and has 48 floors (1.7 million square feet).

 Shreve, Lamb and Harmon designed the building.

 The Building Owners and Managers Association awarded the 2000/2001 Pinnacle Award to 245 Park Avenue.

 The site used to be occupied by the second Grand Central Palace exhibition hall, which was demolished in 1964 to make way for 245 Park Avenue.
</item 17>

<item 18>
Park Avenue House
The Park Avenue House is a high rise residential building located at 2305 Park Avenue in the Park Avenue Historic District in Downtown Detroit, Michigan.

 It was listed on the National Register of Historic Places in 1996.

 It should not be confused with the nearby Park Avenue Hotel, which was demolished in 2015.
</item 18>

<item 19>
Standard Star Building
The Standard Star Building is a historic commercial structure located in the Downtown section of New Rochelle, Westchester County, New York.

 The building, designed by architect Lawrence J. Barnard, was completed in 1924 and is an architecturally significant example of the Italian Renaissance style
in New Rochelle.

 Although it has been altered, these changes occurred only on the Le Count Place façade and the interior of the building.

 The original Standard Star building exterior remains largely unchanged.

 It is further historically significant for its association with a long-published New Rochelle newspaper covering life in New Rochelle.
</item 19>

<item 20>
Miracle Mile (Manhasset)
The Miracle Mile is a prominent shopping district in Manhasset on the North Shore of Long Island in Nassau County, New York.

 The area along Northern Boulevard is well known for its high-end premium open-air shopping center, the Americana Manhasset.
</item 20>
=== END ITEM id=da1708544564e72a ===

=== ITEM id=be581df4a4aa6738 ===
Gold sentences and facts:
Sentence 0: The film is based loosely on Eminem 's actual upbringing , and follows white rapper B - Rabbit ( Eminem ) and his attempt to launch a career in a genre dominated by African - Americans . The title is derived from 8 Mile Road , the highway between the predominantly black city of Detroit and Wayne County and the predominantly White Oakland County and Macomb County suburbs . It was filmed mostly on location .
  Fact 0.0: The film is based loosely on Eminem's actual upbringing.
  Fact 0.1: The film follows white rapper B-Rabbit (Eminem).
  Fact 0.2: B-Rabbit (Eminem) attempts to launch a career in a genre dominated by African-Americans.
  Fact 0.3: The title of the film is derived from 8 Mile Road.
  Fact 0.4: 8 Mile Road is the highway between the predominantly black city of Detroit and Wayne County.
  Fact 0.5: 8 Mile Road is the highway between the predominantly White Oakland County and Macomb County suburbs.
  Fact 0.6: The film was filmed mostly on location.

Retrieved items:
<item 1>
8 Mile (film)
Jimmy works at a car factory . When he asks for extra shifts , his supervisor laughs and dismisses his request on account of his habitual lateness . Jimmy
befriends a woman named Alex . Over time , Jimmy begins to take more responsibility for the direction of his life . When he exhibits an improved attitude and
performance at work , his supervisor grants him the extra shifts he requested . Stephanie receives a notice evicting her and the family as she can not pay rent
. Despite Stephanie 's best attempts to keep the eviction notice a secret , Greg finds out about it . A fight ensues between him and Jimmy , and Greg leaves
Stephanie for good . Jimmy 's friendship with Wink , a radio DJ with ties to a record label promoter , becomes strained after he discovers that Wink does
promotional work for Jimmy 's rivals , a rap group known as the `` Leaders of the Free World . '' At one point , Jimmy and his friends get into a violent brawl
with the Leaders , which is disrupted when Jimmy 's friend Cheddar Bob pulls out a gun and accidentally shoots himself in the leg ; he survives but is confined
to crutches .
</item 1>

<item 2>
8 Mile (film)
Ronnie Specter , Matiki Anoff MTV Movie Awards Best Movie Nominated 8 Mile Best Male Performance Won Eminem Breakthrough Male Performance Won Eminem Online Film
Critics Society Awards Best Breakthrough Performance Nominated Eminem Phoenix Film Critics Society Awards Best Original Song -- Lose Yourself Nominated Eminem
Satellite Awards Best Original Song -- Lose Yourself Nominated Eminem Teen Choice Awards Choice Movie : Drama Nominated 8 Mile Choice Movie Actor : Drama Won
Eminem Choice Movie : Male Breakout Star Won Eminem Choice Crossover Artist Nominated Eminem Choice Movie : Liplock Nominated Eminem and Brittany Murphy World
Soundtrack Awards Best Original Song Written for a Film -- Lose Yourself Nominated Eminem ASCAP Awards Most Performed Song from a Motion Picture -- Lose
Yourself Won Eminem Grammy Award Grammy Award for Record of the Year -- Lose Yourself Nominated Eminem Grammy Award for Song of the Year -- Lose Yourself
Nominated Jeff Bass , Eminem & Luis Resto Grammy Award for Best Rap Song -- Lose Yourself Won Jeff Bass , Eminem & Luis Resto Grammy Award for Best Male Rap
Solo Performance -- Lose Yourself Won Eminem Grammy Award for Best Song Written for Visual Media -- Lose Yourself Nominated Jeff Bass ,
</item 2>

<item 3>
8 Mile (film)
In all rounds of the rap battle , Jimmy has to compete against one member of `` the Leaders . '' After winning the first two rounds , he has to challenge Papa
Doc . He wins by exposing his opponent 's weaknesses as well as his own . With nothing to say in rebuttal , Papa Doc hands the microphone back to Future ,
embarrassed . After being congratulated by Alex and his friends , Jimmy is offered a position by Future , hosting battles at The Shelter . Jimmy declines ,
saying he has to get back to work and to find success his own way . Cast ( edit ) Eminem as Jimmy `` B - Rabbit '' Smith , Jr .
</item 3>

<item 4>
8 Mile (film)
'' Categories : 2002 films English - language films 2000s drama films 2000s musical films American films American coming - of - age films American musical drama
films Films produced by Brian Grazer Films directed by Curtis Hanson Films that won the Best Original Song Academy Award Films about dysfunctional families
Films about music and musicians Films about race and ethnicity Films shot in Michigan Films set in the 1990s Films set in 1995 Films set in Detroit Hip hop
films Hood films Imagine Entertainment films Universal Pictures films African - American films Hidden categories : All articles with dead external links
Articles with dead external links from December 2017 Articles with permanently dead external links Talk Contents About Wikipedia Wikiquote Azərbaycanca Čeština
Dansk Deutsch Eesti Emiliàn e rumagnòl Español Euskara فارسی Français 한국어 Հայերեն Hrvatski Bahasa Indonesia Italiano עברית Kurdî Кыргызча Magyar Македонски
Nederlands 日本 語 Norsk Polski Português Română Русский Simple English
</item 4>

<item 5>
8 Mile (film)
the Wind '' Music : Alan Menken Lyrics : Stephen Schwartz ( 1995 ) `` You Must Love Me '' Music : Andrew Lloyd Webber Lyrics : Tim Rice ( 1996 ) `` My Heart
Will Go On '' Music : James Horner Lyrics : Will Jennings ( 1997 ) `` When You Believe '' Music and lyrics : Stephen Schwartz ( 1998 ) `` You 'll Be in My Heart
'' Music and lyrics : Phil Collins ( 1999 ) `` Things Have Changed '' Music and lyrics : Bob Dylan ( 2000 ) 2001 -- 2010 `` If I Did n't Have You ( Disney song
) '' Music and lyrics : Randy Newman ( 2001 ) `` Lose Yourself '' Music : Eminem , Jeff Bass and Luis Resto Lyrics : Eminem ( 2002 ) `` Into the West '' Music
and lyrics : Fran Walsh , Howard Shore and Annie Lennox ( 2003 ) `` Al otro lado del río '' Music and lyrics : Jorge Drexler ( 2004 ) `` It 's Hard out Here for
a Pimp '' Music and lyrics : Juicy J ,
</item 5>

<item 6>
8 Mile (film)
He was not present at the ceremony , but musician Luis Resto accepted the award . The film has been nominated for 32 awards , winning 11 . ( show ) List of
awards and nominations Year Award Result Recipient 2003 Academy Award Best Original Song -- Lose Yourself Won Eminem , Luis Resto and Jeff Bass Black Reel
Awards Best Original Soundtrack Nominated 8 Mile BMI Film Award for Music Won Eminem Most Performed Song from a Film -- Lose Yourself Won Eminem Broadcast Film
Critics Association Awards Critics Choice Award for Best Song -- Lose Yourself Won Eminem CNOMA Awards Best Make - Up Artist for a Feature Film Nominated Donald
Mowat Chicago Film Critics Association Awards Most Promising Performer Nominated Eminem European Film Awards Screen International Award Nominated Curtis Hanson
Golden Globe Award Best Original Song -- Lose Yourself Nominated Eminem Golden Trailer Awards Best Music Nominated 8 Mile Best of Show Nominated 8 Mile Most
Original Nominated 8 Mile Golden Reel Award Best Sound Editing in a Feature - Music - Musical Nominated Carlton Kaller Hollywood Makeup Artist and Hair Stylist
Guild Awards Best Contemporary Makeup - Feature Nominated Donald Mowat , Ronnie Specter ,
</item 6>

<item 7>
8 Mile (film)
Chicago Sun - Times . Retrieved 2011 - 02 - 27 . Jump up ^ http://apps.tvplex.go.com/ebertandthemovies/audioplayer.cgi?file=021111_8_mile Jump up ^ `` 8 Mile ''
. Rolling Stone . Retrieved 15 September 2016 . Jump up ^ Ramirez , Erika ( November 8 , 2012 ) . `` Top 10 Best Hip - Hop Movies Ever '' . Billboard .
Prometheus Global Media . Retrieved February 17 , 2014 . Jump up ^ Sarris , Andrew ( January 13 , 2003 ) . `` The Best Films of 2002 , And a Few Honorable
Mentions '' . The New York Observer . The New York Observer , LLC . Retrieved February 17 , 2014 . Jump up ^ Schickel , Richard ( December 12 , 2002 ) . `` Top
10 Everything 2002 : Movies ( Schickel ) '' . Time . Time Inc . Retrieved February 17 , 2014 .
</item 7>

<item 8>
8 Mile (film)
He said that Eminem , as an actor , is `` convincing without being too electric '' and `` survives the X-ray truth - telling of the movie camera '' In the At
the Movies with Ebert and Roeper review , both Ebert and Richard Roeper gave the film a thumbs up ; Roeper said that Eminem has a `` winning screen presence ''
and `` raw magic '' to him . He was happy with Rabbit 's `` tender side '' presented through his relationship with the `` adorable '' Greenfield as his sister ,
but felt that Basinger was `` really miscast '' . Roeper said : `` 8 Mile probably wo n't win converts to rap , but it should thrill Eminem fans . '' Peter
Travers gave the film 3.5 out of 4 stars . He said that 8 Mile `` is a real movie , not a fast - buck package to exploit the fan base of a rap nonentity '' that
`` qualifies as a cinematic event by tapping into the roots of Eminem and the fury and feeling that inform his rap . ''
</item 8>

<item 9>
The Divergent Series
In August 2017 , Starz and Lionsgate Television announced that they were beginning to develop the TV series . Recurring cast and characters ( edit ) See also :
List of Divergent characters Character Films Divergent ( 2014 ) The Divergent Series : Insurgent ( 2015 ) The Divergent Series : Allegiant ( 2016 ) The
Divergent Series : Ascendant ( TBA ) Beatrice `` Tris '' Prior Shailene Woodley TBA Tobias `` Four '' Eaton Theo James TBA Christina Zoë Kravitz TBA Peter Hayes
Miles Teller TBA Caleb Prior Ansel Elgort TBA Marcus Eaton Ray Stevenson Tori Wu Maggie Q Jeanine Matthews Kate Winslet Natalie Prior Ashley Judd Eric Coulter
Jai Courtney Max Mekhi Phifer Will Ben Lloyd - Hughes Andrew Prior Tony Goldwyn Lauren Justine Wachsberger Evelyn Johnson - Eaton Naomi Watts TBA Johanna Reyes
Octavia Spencer Uriah Pedrad Keiynan Lonsdale Edgar Jonny Weston David Jeff Daniels TBA Matthew Bill Skarsgård TBA Al Christian Madsen Molly Amy Newbold Edward
Ben Lamb Jack Kang Daniel Dae Kim Marlene Suki
</item 9>

<item 10>
8 Mile (film)
Eminem & Luis Resto The film is recognized by American Film Institute in these lists : 2004 : AFI 's 100 Years . 100 Songs : `` Lose Yourself '' -- # 93 2006 :
AFI 's 100 Years . 100 Cheers -- Nominated References ( edit ) Jump up ^ `` 8 Mile '' . British Board of Film Classification . Retrieved 2012 - 01 - 29 . ^ Jump
up to : 8 Mile at Box Office Mojo Jump up ^ `` Eminem . '' Encyclopedia of Popular Music , 4th ed . Ed . Colin Larkin . Oxford Music Online . Oxford University
Press . Web . 27 Sep. 2016 . Jump up ^ `` Eminem movie tops at US box office '' . RTÉ. 2002 - 11 - 12 . Retrieved 2011 - 10 - 06 . Jump up ^ Hettrick , Scott (
2003 - 03 - 24 ) . `` ' 8 Mile ' DVD 's going far '' . Variety .
</item 10>

<item 11>
8 Mile (film)
At work one day when on lunch break , Jimmy witnesses a rap battle in which an employee insults a gay co-worker , Paul . Jimmy joins the battle and defends Paul
. Alex is impressed by Jimmy 's actions ; they have sex in the factory . Wink arranges for Jimmy to meet with producers at a recording studio , but Jimmy finds
Wink and Alex engaging in intercourse . Enraged , Jimmy attacks Wink as Alex tries to break up their altercation . In retaliation , Wink and the Leaders of the
Free World assault Jimmy outside his mother 's trailer . The leader of the gang , Papa Doc , holds Jimmy at gunpoint , threatening to kill him before being
dissuaded by Wink . Jimmy 's best friend and battle host , Future , pushes him to get revenge by competing against the Leaders of the Free World at the next rap
battle . However , Jimmy 's late - night shift conflicts with the timing of the next battle tournament . A goodbye visit from Alex , who is moving to New York ,
changes his mind about competing , and Paul agrees to cover his shift at work as a favor while Jimmy goes to the battle .
</item 11>

<item 12>
8 Mile (film)
The site 's consensus is that `` Even though the story is overly familiar , there 's enough here for an engaging ride . '' On Metacritic , which assigns a
weighted mean rating out of 100 reviews from film critics , the film has rating score of 77 based on 38 reviews , which indicates `` generally favorable reviews
'' . CinemaScore polls conducted during the opening weekend revealed the average grade cinemagoers gave 8 Mile was B+ on an A+ to F scale , with the core under
- 21 demographics giving it an A . Roger Ebert gave the film 3 out of 4 stars . He said that we `` are hardly started in 8 Mile , and already we see that this
movie stands aside from routine debut films by pop stars '' and that it is `` a faithful reflection of his myth '' .
</item 12>

<item 13>
8 Mile (film)
American Film Institute . Retrieved 2016 - 08 - 14 . Jump up ^ `` AFI 's 100 Years ... 100 Cheers Nominees '' ( PDF ) . Retrieved 2016 - 08 - 14 . External
links ( edit ) Detroit portal Film portal 2000s portal Hip hop portal Eminem portal Wikiquote has quotations related to : 8 Mile Official website 8 Mile on IMDb
8 Mile at AllMovie 8 Mile at Box Office Mojo 8 Mile at Rotten Tomatoes 8 Mile at Metacritic Films directed by Curtis Hanson Sweet Kill ( 1973 ) The Little
Dragons ( 1979 ) Losin ' It ( 1983 ) The Children of Times Square ( 1986 ) The Bedroom Window ( 1987 ) Bad Influence ( 1990 ) The Hand That Rocks the Cradle (
1992 ) The River Wild ( 1994 ) L.A.
</item 13>

<item 14>
8 Mile (film)
8 Mile ( film ) - wikipedia 8 Mile ( film ) Jump to : navigation , search 8 Mile Theatrical release poster Directed by Curtis Hanson Produced by Curtis Hanson
Brian Grazer Jimmy Iovine Written by Scott Silver Starring Eminem Kim Basinger Brittany Murphy Mekhi Phifer Music by Eminem Cinematography Rodrigo Prieto Edited
by Jay Rabinowitz Production company Imagine Entertainment Distributed by Universal Pictures Release date November 8 , 2002 ( 2002 - 11 - 08 ) Running time 110
minutes Country United States Language English Budget $41 million Box office $242.9 million 8 Mile is a 2002 American hip hop drama film written by Scott Silver
, directed by Curtis Hanson , and starring Eminem , Mekhi Phifer , Brittany Murphy , Michael Shannon , and Kim Basinger . The film is based loosely on Eminem 's
actual upbringing , and follows white rapper B - Rabbit ( Eminem ) and his attempt to launch a career in a genre dominated by African - Americans .
</item 14>

<item 15>
8 Mile (film)
The title is derived from 8 Mile Road , the highway between the predominantly black city of Detroit and Wayne County and the predominantly White Oakland County
and Macomb County suburbs . It was filmed mostly on location . 8 Mile was a critical and commercial success . Eminem won the Academy Award for Best Original
Song for `` Lose Yourself . '' Contents ( hide ) 1 Plot 2 Cast 3 Music 4 Reception 4.1 Box office 4.2 Critical reception 4.3 Top lists 4.4 Awards and honors 5
References 6 External links Plot ( edit ) In 1995 in Detroit , Jimmy `` B - Rabbit '' Smith Jr. is a blue - collar worker from a poor family . He has moved back
north of 8 Mile Road to the run - down trailer home in Warren , Michigan of his alcoholic mother Stephanie , his little sister Lily , and Stephanie 's abusive
live - in boyfriend Greg . Although encouraged by his friends , Jimmy worries about his potential as a rapper . He falters during a rap battle one night at a
local venue , the Shelter , and he leaves the stage humiliated . Jimmy works at a car factory .
</item 15>

<item 16>
8 Mile (film)
Eminem features on five tracks from the album . It was released under the Shady / Interscope label and spawned Eminem 's first number 1 US single `` Lose
Yourself '' . The album debuted at number one on the U.S. Billboard 200 Albums Chart that year with over 702,000 copies sold and 507,000 sold in the second week
also finishing the year as the fifth best - selling album of 2002 with US sales of 3.2 million , despite only two months of release . It also reached # 1 on the
UK Compilations Chart and the Australian ARIAnet Albums Chart . It also spawned a follow up soundtrack , More Music from 8 Mile , consisting of songs that
appear in 8 Mile that were current singles during the film 's time setting of 1995 . The album was also made in a clean edition removing most of the strong
profanity and violent content . Reception ( edit ) Box Office ( edit ) 8 Mile opened at # 1 with $51,240,555 in its opening weekend , the then second highest
opening for an R - rated movie in the U.S.
</item 16>

<item 17>
8 Mile (film)
He praised Hanson 's directing and the performances , and compared the final battle with Papa Doc to the fight between Rocky Balboa and Apollo Creed in Rocky .
Top lists ( edit ) 8 Mile has been named in various year - end and all - time top lists : 2nd -- Billboard ( Erika Ramirez ) : Top 10 Best Hip - Hop Movies Ever
7th -- The New York Observer ( Andrew Sarris ) : The 10 Best English - Language Films of 2002 9th -- Time ( Richard Schickel ) : Top 10 Movies of 2002 10th --
Rolling Stone ( Peter Travers ) : The Best Movies of 2002 N / A -- The Daily Californian : Best Films of 2002 Awards and honors ( edit ) In 2003 , Eminem won
the Academy Award for Best Original Song at the 75th Academy Awards , for his single `` Lose Yourself '' from the soundtrack of 8 Mile . Thus he became the
first hip hop artist ever to win an Academy Award . He was not present at the ceremony , but musician Luis Resto accepted the award .
</item 17>

<item 18>
8 Mile (film)
Cast ( edit ) Eminem as Jimmy `` B - Rabbit '' Smith , Jr . Mekhi Phifer as Future , Jimmy 's closest friend and the rap battle host Brittany Murphy as Alex
Latourno , Jimmy 's love interest Kim Basinger as Stephanie , Jimmy and Lily 's mother Anthony Mackie as Papa Doc Michael Shannon as Greg Buehl , Stephanie 's
boyfriend Eugene Byrd as Wink Evan Jones as Cheddar Bob , Jimmy 's friend Omar Benson Miller as Sol George , Jimmy 's friend and Iz 's brother De'Angelo Wilson
as DJ Iz , Jimmy 's friend and Sol 's brother Taryn Manning as Janeane , Jimmy 's ex-girlfriend Proof as Lil ' Tic Xzibit as Mike ( Male Lunch Truck Rapper )
Craig Chandler as Paul Obie Trice as Male parking lot rapper Chloe Greenfield as Lily , Jimmy 's sister John Singleton as Bouncer Miz Korona as Vanessa ( Female
Lunch Truck Rapper ) Brandon T. Jackson ( uncredited ) as a Chin Tiki club - foe Music ( edit ) Main article : Music from and Inspired by the Motion Picture 8
Mile Music from and Inspired by the Motion Picture 8 Mile is the soundtrack to 8 Mile .
</item 18>

<item 19>
8 Mile (film)
The film would go on to gross $116,750,901 domestically , and $126,124,177 overseas for a total of $242,875,078 worldwide . The film 's final domestic gross
would hold the film at # 3 in Box Office Mojo 's `` Pop Star Debuts '' list , behind Austin Powers in Goldmember ( Beyoncé ) and The Bodyguard ( Whitney Houston
) . The 8 Mile DVD , which was released on March 18 , 2003 , generated $75 million in sales and rentals in its first week , making it the biggest DVD debut ever
for an R - rated movie and putting it in the all - time Top 10 for first week home video sales for a movie . A VHS version was also released on the same date .
Critical reception ( edit ) 8 Mile received positive reviews , with critics praising the music and Eminem 's performance . Review aggregator Rotten Tomatoes
reports the film is `` Certified Fresh '' , with 76 % of 206 professional critics giving the film a positive review and a rating average of 7.0 out of 10 .
</item 19>

<item 20>
8 Mile (film)
`` ' 8 Mile ' DVD 's going far '' . Variety . Retrieved 2011 - 09 - 20 . Jump up ^ `` Eminem Stars in ' 8 MILE ' Coming to DVD and VHS March 18 , 2003 '' . PR
Newswire. 2003 - 01 - 30 . Retrieved 2011 - 09 - 20 . Jump up ^ `` 8 Mile Movie Reviews '' . Rotten Tomatoes . Archived from the original on 2008 - 07 - 30 .
Retrieved 2008 - 07 - 30 . Jump up ^ `` 8 Mile '' . Metacritic . Retrieved 15 September 2016 . Jump up ^ `` Box Office Prophets : Box Office Report for November
8 - 10 , 2002 '' . Box Office Prophets . Retrieved 15 September 2016 . Jump up ^ `` 8 Mile '' . Chicago Sun - Times . Retrieved 2011 - 02 - 27 .
</item 20>
=== END ITEM id=be581df4a4aa6738 ===
