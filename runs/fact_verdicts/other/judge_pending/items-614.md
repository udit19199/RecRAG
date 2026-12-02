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

=== ITEM id=4793292610f7cee7 ===
Gold sentences and facts:
Sentence 0: In 1980 , The Shining became the basis for a film adaptation directed by Stanley Kubrick . Kubrick 's vision for the movie differed from King 's significantly in many ways , including the portrayal of the Overlook Hotel . The exteriors of Kubrick 's Overlook were supplied by the Timberline Lodge on the slopes of Mt . Hood in Oregon . Inspiration for the interior sets ( erected at Elstree Studios in England ) came from the 1927 Ahwahnee Hotel in Yosemite National Park . The management of the Timberline Lodge , fearful that guests would refuse to stay in their Room 217 if it were featured in a horror movie , insisted that Kubrick change the haunted room in the film to Room 237 .
  Fact 0.0: The Shining became the basis for a film adaptation in 1980.
  Fact 0.1: The Shining film adaptation was directed by Stanley Kubrick.
  Fact 0.2: Kubrick's vision for the movie differed from Stephen King's significantly in many ways.
  Fact 0.3: Kubrick's vision differed from King's in the portrayal of the Overlook Hotel.
  Fact 0.4: The exteriors of Kubrick's Overlook were supplied by the Timberline Lodge.
  Fact 0.5: The Timberline Lodge is on the slopes of Mt. Hood in Oregon.
  Fact 0.6: Inspiration for the interior sets of the Kubrick film came from the 1927 Ahwahnee Hotel in Yosemite National Park.
  Fact 0.7: The interior sets were erected at Elstree Studios in England.
  Fact 0.8: The management of the Timberline Lodge was fearful that guests would refuse to stay in their Room 217 if it were featured in a horror movie.
  Fact 0.9: The management of the Timberline Lodge insisted that Kubrick change the haunted room in the film to Room 237.

Retrieved items:
<item 1>
The Stanley Hotel
Famous guests ( edit ) The Stanley Hotel has hosted the following persons of note : 1934 - Erich Fromm , the German psychoanalyst 1936 - Gov. Alf Landon ( R ,
Kansas ) : opponent to Franklin Delano Roosevelt 's re-election 1974 - Stephen King , author who was inspired to write The Shining from his stay in room 217
1976 - Bob Dylan & Joan Baez , classic rock icons during the Rolling Thunder Revue tour 1994 - HM Emperor Akihito of Japan with consort and crown prince , on a
state visit to the US Ownership History ( edit ) 1908 - 26 - Freelan Oscar Stanley 1926 - 29 - The Stanley Corporation 1929 - 30 - Freelan Oscar Stanley 1930 -
?
</item 1>

<item 2>
The Stanley Hotel
New York Times . Retrieved 17 September 2015 . ^ Jump up to : Beahm , George ( September 1998 ) . Stephen King from A to Z : An Encyclopedia of His Life and
Work . Andrews McMeel Publishing . ISBN 9780836269147 . Jump up ^ `` The Stephen King Companion '' Beahm , George Andrews McMeel press 1989 Jump up ^ `` Stephen
King Country '' Beahm , George Running Press 1999 Jump up ^ Vvdailypress.com Archived October 18 , 2006 , at the Wayback Machine . Jump up ^ `` Stephen King :
America 's Best Loved Boogeyman '' Beahm , George Andrews McMeel Press 1998 Jump up ^ `` Stanley Hotel Ghost Story '' . Allstays.com . Retrieved 2007 - 05 - 09
. Jump up ^ McHargue , Brad . `` Inaugural Stanley Film Festival to Showcase Independent Horror Cinema May 2 -- 5 at the Stanley Hotel '' . Mile High Cinema .
Retrieved 19 February 2013 .
</item 2>

<item 3>
The Stanley Hotel
Room 217 remains the hotel 's most requested accommodation . Film location and arts venue ( edit ) In 1980 , The Shining became the basis for a film adaptation
directed by Stanley Kubrick . Kubrick 's vision for the movie differed from King 's significantly in many ways , including the portrayal of the Overlook Hotel .
The exteriors of Kubrick 's Overlook were supplied by the Timberline Lodge on the slopes of Mt . Hood in Oregon . Inspiration for the interior sets ( erected at
Elstree Studios in England ) came from the 1927 Ahwahnee Hotel in Yosemite National Park . The management of the Timberline Lodge , fearful that guests would
refuse to stay in their Room 217 if it were featured in a horror movie , insisted that Kubrick change the haunted room in the film to Room 237 . In 1997 The
Shining TV series was produced , with the Stanley Hotel as the primary shooting location . A playhouse version of the main building which adorned the lawn of
the Overlook Hotel in the series can be viewed in the basement of the Stanley .
</item 3>

<item 4>
The Stanley Hotel
Approximately five miles from the entrance to Rocky Mountain National Park , the Stanley offers panoramic views of Lake Estes , the Rockies and especially Long
's Peak . It was built by Freelan Oscar Stanley of Stanley Steamer fame and opened on July 4 , 1909 , catering to the American upper class at the turn of the
century . The hotel and its surrounding structures are listed on the National Register of Historic Places . The Stanley Hotel hosted the horror novelist Stephen
King , serving as inspiration for the Overlook Hotel in his 1977 bestseller The Shining and its 1980 film adaption of the same name , as well as the location
for the 1997 miniseries . Today , it includes a restaurant , spa , and bed - and - breakfast and provides guided tours which feature the history and alleged
paranormal activity of the site .
</item 4>

<item 5>
The Stanley Hotel
Contents ( hide ) 1 History 2 Gallery 3 Architecture 3.1 Main Building 3.2 Concert Hall 3.3 The Lodge 3.4 The Hedge Maze 4 The Shining 5 Film location and arts
venue 6 Haunted reputation 7 Famous Guests 8 Ownership History 9 See also 10 References 11 External links History ( edit ) In 1903 , the Yankee steam - powered
car inventor Freelan Oscar Stanley ( 1849 - 1940 ) was stricken with a life - threatening resurgence of tuberculosis . The most highly recommended treatment of
the day was fresh , dry air with lots of sunlight and a hearty diet . Therefore , like many `` lungers '' of his day , Stanley resolved to take the curative air
of Rocky Mountain Colorado . He and Flora arrived in Denver in March and , in June , decided to spend the rest of the summer in the mountains , in Estes Park .
Over the course of the season , Stanley 's health improved dramatically . Impressed by the beauty of the valley and grateful for his recovery , he decided to
return every year .
</item 5>

<item 6>
The Stanley Hotel
Stanley holding one of his violins . The sculpture was installed and dedicated on September 29 , 2016 . They used another hotel to film the outside shots and
the Stanley for inside shots . The Shining ( edit ) Cover of The Shining , first edition , 1977 On October 30 , 1974 , horror writer Stephen King and his wife
Tabitha spent one night at the Stanley Hotel during their one year of residency in Boulder , Colorado . They were driving through Estes Park as night approached
when they happened upon the Stanley Hotel . They decided to book a room and , upon checking in , discovered that they were the only overnight guests . `` They
were just getting ready to close for the season , and we found ourselves the only guests in the place -- with all those long , empty corridors . '' He and his
wife were served dinner in an empty dining room accompanied by canned orchestral music . `` Except for our table all the chairs were up on the tables . So the
music is echoing down the hall , and , I mean , it was like God had put me there to hear that and see those things . ''
</item 6>

<item 7>
The Stanley Hotel
The hedge maze ( edit ) In 2015 , the open area in front of the hotel , originally a driveway for Stanley Steamers and a promenade for guests to enjoy mountain
views , was replaced with a hedge maze . This non-historic feature was added to evoke the hotel 's connection to The Shining . Although a hedge maze features
prominently in Stanley Kubrick 's version of The Shining , no such feature can be found in Stephen King 's novel . The lawn of the Overlook Hotel , as King
imagined it , was adorned with topiary animals and it was set that way for the shooting of the miniseries in 1996 . Historically , neither feature existed at
the Stanley . The design was the result of a competition , chosen from amongst 300 entrants from across the globe . The winning submission was designed by New
York architect Mairim Dallaryan Standing . In 2016 , John Cullen , owner of the Stanley Hotel , announced a competition for a sculpture to be the centerpiece of
the terrace in front of the hotel . Sculptors Sutton Betti and Daniel Glanz won the competition with a sculpture of F.O.
</item 7>

<item 8>
The Stanley Hotel
- Roe Emery Maurice L. Albertson , Civil Engineer at CSU Maxwell Abbell , Chicago real estate investor 1995 -- present - Grand Heritage Hotel Group See also (
edit ) Freelan Oscar Stanley The Shining ( novel ) The Shining ( film ) The Shining ( miniseries ) Colonial Revival Architecture Estes Park , CO National
Register of Historic Places listings in Larimer County , Colorado References ( edit ) ^ Jump up to : National Park Service ( 2008 - 04 - 15 ) . `` National
Register Information System '' . National Register of Historic Places . National Park Service . ^ Jump up to : `` Rocky Mountain Legends '' .
LegendsOfAmerica.com . Missing or empty url = ( help ) ; access - date = requires url = ( help ) ^ Jump up to : `` Rocky Mountain National Park - Culture '' .
US-Parks.com . Retrieved 2007 - 05 - 10 . Jump up ^ Turkewitz , Julie ( 3 September 2015 ) . `` Hotel That Inspired ' The Shining ' Builds on Its Eerie Appeal
'' . New York Times . Retrieved 17 September 2015 .
</item 8>

<item 9>
The Stanley Hotel
The Hotel has also been used as a filming location for other movies and TV shows ; most notably , as the fictional `` Hotel Danbury '' of Aspen , CO , in the
1994 film Dumb and Dumber . From 2013 to 2015 , the hotel property hosted the Stanley Film Festival , an independent horror film festival operated by the Denver
Film Society , held in early May . The festival featured screenings , panels , student competitions , audience awards and receptions . The Stanley Film Festival
was put on hiatus in 2016 , and canceled for 2017 . The historic Stanley Concert Hall serves as venue for various musical groups such as country - punk band
Murder By Death which has performed a Shining - themed series of concerts in the space . Haunted reputation ( edit ) Despite a peaceful early history , in the
years following the publication of The Shining , The Stanley Hotel has gained a reputation among paranormal investigators for frequent activity . The hotel
offers guided `` Ghost Tours '' to guests and visitors which feature spaces reputed to be exceptionally active . The hotel has also served as a location for
numerous paranormal investigation shows such as Ghost Hunters and Ghost Adventures .
</item 9>

<item 10>
The Stanley Hotel
That night , according to King , `` I dreamed of my three - year - old son running through the corridors , looking back over his shoulder , eyes wide ,
screaming . He was being chased by a fire - hose . I woke up with a tremendous jerk , sweating all over , within an inch of falling out of bed . I got up , lit
a cigarette , sat in a chair looking out the window at the Rockies , and by the time the cigarette was done , I had the bones of The Shining firmly set in my
mind . '' The Shining was published in 1977 and became the third great success of King 's career after Carrie and ' Salem 's Lot . The Overlook Hotel - the
fictional hotel in King 's book inspired by the Stanley - is an evil entity haunted by its many victims . Room 217 of the Overlook features prominently in the
novel , having been the room where King spent the night at the Stanley . This is the room on the second floor in the center of the west wing with a balcony
overlooking the south terrace . Room 217 remains the hotel 's most requested accommodation .
</item 10>
=== END ITEM id=4793292610f7cee7 ===

=== ITEM id=9c6355d5d666dd37 ===
Gold sentences and facts:
Sentence 0: Windows Defender , officially called Windows Defender Antivirus in Windows 10 Creators Update , is an anti-malware component of Microsoft Windows.It was first released as a free antispyware program download for Windows XP , shipped with Windows Vista and Windows 7 and made into a full antivirus program replacing Microsoft Security Essentials as part of Windows 8 and later versions .
  Fact 0.0: Windows Defender is an anti-malware component of Microsoft Windows.
  Fact 0.1: Windows Defender is officially called Windows Defender Antivirus in Windows 10 Creators Update.
  Fact 0.2: Windows Defender was first released as a free antispyware program download for Windows XP.
  Fact 0.3: Windows Defender shipped with Windows Vista.
  Fact 0.4: Windows Defender shipped with Windows 7.
  Fact 0.5: Windows Defender was made into a full antivirus program as part of Windows 8 and later versions.
  Fact 0.6: Windows Defender replaced Microsoft Security Essentials as part of Windows 8 and later versions.

Retrieved items:
<item 1>
Windows Defender
Jump up ^ Hau , Kevin ( 23 June 2009 ) . `` Windows Defender and Microsoft Security Essentials '' . Microsoft Answers . Microsoft Corporation . Retrieved 8 May
2011 . Jump up ^ Marius , Marius Oiaga ( 30 August 2010 ) . `` Microsoft Security Essentials 1.0 and 2.0 Disable Windows Defender '' . Softpedia . SoftNews NET
SRL . Retrieved 8 May 2011 . Jump up ^ Windows 8 Consumer Preview : Set Up Windows 8 with the Web Installer Jump up ^ `` Protect your PC '' . Support ( 12 ed .
) . Microsoft . 8 September 2016 . Retrieved 14 December 2016 . Jump up ^ Lich , Brian ( 18 May 2017 ) . `` Windows Defender Antivirus in the Windows Defender
Security Center app '' . docs.microsoft.com . Microsoft . Jump up ^ Popa , Bogdan ( 24 August 2017 ) . `` Quick Tip : Use the Old Windows Defender in Windows 10
Creators Update '' . Softpedia . SoftNews .
</item 1>

<item 2>
Windows Defender
Windows Defender ( Beta 2 ) was released on February 13 , 2006 . It featured the program 's new name and a significant user interface redesign . The core engine
was rewritten in C++ , unlike the original GIANT - developed one , which was written in Visual Basic . This improved the application 's performance . Also ,
since beta 2 , the program works as a Windows service , unlike earlier releases , which enables the application to protect the computer even when a user is not
logged on . Beta 2 also requires Windows Genuine Advantage validation . However , Windows Defender ( Beta 2 ) did not contain some of the tools found in
Microsoft AntiSpyware ( Beta 1 ) ; Microsoft removed the System Inoculation , Secure Shredder and System Explorer tools found in MSAS ( Beta 1 ) as well as the
Tracks Eraser tool , which allowed users to easily delete many different types of temporary files related to Internet Explorer 6 , including HTTP cookies , web
cache , and Windows Media Player playback history . Microsoft later released German and Japanese versions of Windows Defender ( Beta 2 ) . General availability
( edit ) On October 24 , 2006 , Microsoft released Windows Defender .
</item 2>

<item 3>
Windows Defender
wikipedia.org/w/index.php?title=Windows_Defender&oldid=818651625 '' Categories : Microsoft software Microsoft Windows security technology Windows - only
freeware Spyware removal Windows components 2006 software Windows security software Hidden categories : CS1 German - language sources ( de ) CS1 Japanese -
language sources ( ja ) Articles needing additional references from July 2009 All articles needing additional references Talk Search Contents About Wikipedia
Čeština Dansk Deutsch Ελληνικά Español فارسی Français 한국어 Bahasa Indonesia Italiano עברית Bahasa Melayu Nederlands 日本 語 Norsk Polski Português Română Русский
සිංහල Simple English Suomi Svenska Tagalog தமிழ் ไทย Türkçe Українська Tiếng Việt 中文 Edit links This page was last edited on 4 January 2018 , at 20 : 09 . Text
is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 3>

<item 4>
Windows Defender
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 4>

<item 5>
Windows Defender
For Windows Windows Firewall ( 2001 ) Baseline Security Analyzer ( 2004 ) Malicious Software Removal Tool ( 2005 ) Windows Defender ( 2006 ) Microsoft
SmartScreen ( 2006 ) Microsoft Security Essentials ( 2009 ) Microsoft Safety Scanner ( 2011 ) For Windows Server Exchange Online Protection ( 2007 ) System
Center Data Protection Manager ( 2007 ) Identity Manager ( 2010 ) Discontinued MSAV ( 1993 ) Threat Management Gateway ( 1997 ) OneCare Safety Scanner ( 2006 )
Unified Access Gateway ( 2007 ) Windows Live OneCare ( 2006 ) RootkitRevealer ( 2006 ) Related topics Data Execution Prevention Kernel Patch Protection
Mandatory Integrity Control MS Antivirus ( malware ) User Account Control Computer security portal Microsoft portal Software portal Microsoft Windows components
Management tools App Installer Command Prompt Control Panel Applets Device Manager Disk Cleanup Disk Defragmenter Driver Verifier Event Viewer IExpress
Management Console Netsh Performance Monitor Recovery Console Resource Monitor Settings Sysprep System Configuration System File Checker System Information
System Policy Editor System Restore Task Manager Windows Error Reporting Windows Ink Windows Installer PowerShell Windows Update Windows Insider WinRE WMI Apps
Alarms & Clock Calculator Calendar Camera Character Map Cortana Edge
</item 5>

<item 6>
Windows Defender
General availability ( edit ) On October 24 , 2006 , Microsoft released Windows Defender . It supports Windows XP and Windows Server 2003 ; however , unlike the
betas , it does not run on Windows 2000 . Conversion to antivirus ( edit ) Windows Defender was released with Windows Vista and Windows 7 , serving as their
built - in antispyware component . In Windows Vista and Windows 7 , Windows Defender was superseded by Microsoft Security Essentials , an antivirus product from
Microsoft which provided protection against a wider range of malware . Upon installation , Microsoft Security Essentials disabled and replaced Windows Defender
. In Windows 8 , Microsoft upgraded Windows Defender into an antivirus program very similar to Microsoft Security Essentials for Windows 7 and using the same
virus definition updates . MSE itself does not run on Windows versions beyond 7 . In Windows 8 and Windows 10 , Windows Defender is on by default . It switches
itself off upon installation of a third party anti-virus package . Starting with Windows 10 , Microsoft began to transfer the control of Windows Defender out of
its native client . Initially , its `` Settings '' dialog box was replaced by dedicated page in the Settings app .
</item 6>

<item 7>
Windows Defender
Retrieved 13 June 2017 . Jump up ^ `` How to Remove an Active - X Control in Windows '' . Microsoft . Retrieved 31 December 2017 . Jump up ^
http://www.windowscentral.com/whats-new-windows-defender-windows-10-anniversary-update ^ Jump up to : Thurrot , Paul ( 6 October 2010 ) . `` Microsoft Windows
Anti-Spyware Preview : Paul Thurott 's SuperSite for Windows '' . SuperSite for Windows . Retrieved 26 November 2013 . Jump up ^ `` Microsoft Acquires
Anti-Spyware Leader GIANT Company '' . PressPass . Microsoft . December 16 , 2004 . Retrieved 11 November 2009 . Jump up ^ `` Gates Highlights Progress on
Security , Outlines Next Steps for Continued Innovation '' . PressPass . Microsoft Corporation . February 15 , 2005 . Retrieved 11 November 2009 . Jump up ^
Thurrott , Paul ( 14 February 2006 ) . `` Windows Defender Beta 2 Review : Paul Thurrott 's SuperSite for Windows '' .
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
Windows Defender
Contents ( hide ) 1 Basic features 2 History 2.1 Beta 2.2 General availability 2.3 Conversion to antivirus 3 Advanced features 4 Windows Vista - specific
functionality 5 Windows Defender Offline 6 Mitigated security vulnerability 7 See also 8 References 9 External links Basic features ( edit ) Before Windows 8 ,
Windows Defender protected against spyware . It included a number of real - time security agents that monitored several common areas of Windows for changes
which might have been caused by spyware . It also included the ability to easily remove installed ActiveX software. Windows Defender featured integrated support
for Microsoft SpyNet that allows users to report to Microsoft what they consider to be spyware , and what applications and device drivers they allow to be
installed on their system . Protection against viruses was added in Windows 8 ; Windows Defender in Windows 8 resembles Microsoft Security Essentials ( MSE )
and uses the same virus definitions . In Windows 10 , Windows Defender settings are controlled by the Settings app , and the Settings button opens the Settings
app . In the Windows 10 Anniversary Update , toast notifications appear to announce the results of a scan , even if no viruses are found .
</item 9>

<item 10>
Windows Defender
Windows Defender - wikipedia Windows Defender Jump to : navigation , search Not to be confused with Windows Defender Security Center . This article needs
additional citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and
removed . ( July 2009 ) ( Learn how and when to remove this template message ) Windows Defender A component of Microsoft Windows Windows Defender Antivirus , as
appears in the Windows 10 Creators Update Details Type Antivirus software on Windows 8 and later ; formerly spyware removal software Included with Windows Vista
and later , Windows Server 2016 Also available for Windows XP and Windows Server 2003 Support status Same as the version of Windows with which it is integrated
Related components Microsoft Security Essentials Windows Defender Security Center Windows Defender , officially called Windows Defender Antivirus in Windows 10
Creators Update , is an anti-malware component of Microsoft Windows.It was first released as a free antispyware program download for Windows XP , shipped with
Windows Vista and Windows 7 and made into a full antivirus program replacing Microsoft Security Essentials as part of Windows 8 and later versions .
</item 10>

<item 11>
Windows Defender
Security agents Security agents monitor the computer for malicious activities . Auto Start -- Monitors lists of programs that are allowed to automatically run
when the user starts the computer System Configuration ( settings ) -- Monitors security - related settings in Windows Internet Explorer Add - ons -- Monitors
programs that automatically run when the user starts Internet Explorer Internet Explorer Configurations ( settings ) -- Monitors browser security settings
Internet Explorer Downloads -- Monitors files and programs that are designed to work with Internet Explorer Services and Drivers -- Monitors services and
drivers as they interact with Windows and programs Application Execution -- Monitors when programs start and any operations they perform while running
Application Registration -- Monitors tools and files in the operating system where programs can register to run at any time Windows Add - ons -- Monitors add -
on programs for Windows Software Explorer The Advanced Tools section allows users to discover potential vulnerabilities with a series of Software Explorers .
They provide views of startup programs , currently running software , network connected applications , and Winsock providers ( Winsock LSPs ) . In each Explorer
, every element is rated as either `` Known '' , `` Unknown '' or `` Potentially Unwanted '' .
</item 11>

<item 12>
Windows Defender
Initially , its `` Settings '' dialog box was replaced by dedicated page in the Settings app . In Windows 10 Creators Update , Windows Defender is renamed
Windows Defender Antivirus to distinguish it from Windows Defender Security Center . The latter has become the default avenue to interface with Windows Defender
. While there is no shortcut on the Start menu for Windows Defender 's native client , it can still run . Advanced features ( edit ) Windows Defender
successfully blocks the EICAR test file Real - time protection In the Windows Defender options , the user can configure real - time protection options . Browser
integration Integration with Internet Explorer and Microsoft Edge enables files to be scanned as they are downloaded to detect malicious software inadvertently
downloaded . Although it does not integrate with non-Microsoft web browsers , Windows Defender scans for malicious downloaded files as part of its real - time
protection . Windows 10 's Anniversary Update introduced Limited Periodic Scanning , which optionally allows Windows Defender to scan a system periodically if
another antivirus app is installed . It also introduced Block at First Sight , which uses machine learning to predict whether a file is malicious . Windows
Vista - specific functionality ( edit ) Windows Defender had additional functionality in Windows Vista which was removed in subsequent versions of Windows .
</item 12>

<item 13>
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
</item 13>

<item 14>
Windows Defender
The first and last categories carry a link to learn more about the particular item , and the second category invites users to submit the program to Microsoft
SpyNet for analysis by community members . The Software Explorer feature has been removed from Windows Defender in Windows 7 . Notification of startup programs
that run as an administrator Windows Defender in Windows Vista automatically blocks all startup items that require administrator privileges to run ( this is
considered suspicious behavior for a startup item ) . This automatic blocking is related to the User Account Control functionality in Windows Vista , and
requires users to manually run each of these startup items each time they log in if they desire the item to run at startup . User interface In Windows Vista ,
it is possible to close the window and have the program run in the system tray while a scan is running . However , in Windows 7 , this functionality was removed
and the window must remain open while a scan is running . Windows Defender offline ( edit ) Windows Defender Offline ( formerly known as Standalone System
Sweeper Beta ) is a bootable standalone antimalware program that runs from a bootable disk and is designed to scan infected systems while their operating
systems are offline .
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
Windows Defender
The same update introduced a new flat logo . History ( edit ) Beta ( edit ) Microsoft AntiSpyware Beta 1 ( Version 1.0. 701 ) Windows Defender is based on GIANT
AntiSpyware , which was originally developed by GIANT Company Software , Inc . The company 's acquisition was announced by Microsoft on December 16 , 2004 .
While the original GIANT AntiSpyware supported older Windows versions , support for the Windows 9x line of operating systems was later dropped . The first beta
version of Microsoft AntiSpyware was released on January 6 , 2005 and was basically a repackaged GIANT AntiSpyware . More builds were released in 2005 , with
the last Beta 1 refresh released on November 21 , 2005 . At the 2005 RSA Security conference , Chief Software Architect and co-founder of Microsoft , Bill Gates
, announced that Windows Defender ( which was known as Microsoft AntiSpyware prior to November 4 , 2005 ) would be made available free of charge to all validly
licensed Windows 2000 , Windows XP , and Windows Server 2003 users to help secure their systems against the increasing malware threat .
</item 16>

<item 17>
Windows Defender
Softpedia . SoftNews . Jump up ^ Williams , Wayne ( 24 August 2017 ) . `` How to get the classic Windows Defender back on Windows 10 Creators Update '' .
BetaNews . Jump up ^ http://www.windowscentral.com/whats-new-windows-defender-windows-10-anniversary-update Jump up ^
http://betanews.com/2016/11/18/windows-10-block-at-first-sight-protection-in-windows-defender/ Jump up ^ `` Using Software Explorer in Windows Defender '' .
Support . Microsoft . Archived from the original on October 14 , 2009 . Retrieved April 26 , 2017 . Jump up ^ O'Reilly , Dennis ( April 22 , 2008 ) . ``
Software Explorer keeps unneeded apps from auto - starting '' . CNET . CBS Interactive . Retrieved May 9 , 2015 . Jump up ^ Thurrott , Paul ( October 6 , 2010 )
. `` Windows 7 Annoyances '' . Supersite for Windows . Penton . Retrieved May 9 , 2015 .
</item 17>

<item 18>
Windows Defender
`` Windows Defender Beta 2 Review : Paul Thurrott 's SuperSite for Windows '' . SuperSite for Windows . Retrieved 26 November 2013 . Jump up ^ `` Windows
Defender : Startseite '' ( in German ) . Microsoft Corporation . Archived from the original on 30 January 2009 . Retrieved 8 May 2011 . Jump up ^ `` マイクロソフト
セキュリティ At Home '' ( in Japanese ) . Microsoft Corporation . Archived from the original on 18 January 2010 . Retrieved 8 May 2011 . Jump up ^ Thurrott , Paul (
24 October 2006 ) . `` Finally , Microsoft Ships Windows Defender '' . Windows IT Pro . Retrieved 8 May 2011 . Jump up ^ Thurrott , Paul ( 18 June 2009 ) . ``
Microsoft Security Essentials Public Beta '' . Paul Thurrott 's SuperSite for Windows . Retrieved 8 May 2011 . Jump up ^ Hau , Kevin ( 23 June 2009 ) .
</item 18>

<item 19>
Windows Defender
NET Framework Universal Windows Platform Windows Mixed Reality Windows Runtime WinUSB Games Solitaire Collection Discontinued Games 3D Pinball Chess Titans
FreeCell Hearts InkBall Hold ' Em Purble Place Reversi Spider Solitaire Solitaire Tinker Apps ActiveMovie Anytime Upgrade Address Book Backup and Restore
Cardfile CardSpace Contacts Desktop Gadgets Diagnostics DriveSpace DVD Maker Easy Transfer Fax File Manager Food & Drink Help and Support Center Health &
Fitness HyperTerminal Internet Explorer Journal Media Center Meeting Space Messaging Messenger Mobile Device Center Movie Maker MSN Dial - up NetMeeting
NTBackup Outlook Express Travel Photo Gallery Photo Viewer Program Manager Steps Recorder WinHelp Write Others ScanDisk File Protection Media Control Interface
Next - Generation Secure Computing Base POSIX subsystem Interix Video for Windows Windows SideShow Windows Services for UNIX Windows System Assessment Tool
WinFS Spun off to Microsoft Store DVD Player Hover ! Mahjong Minesweeper Antivirus software Companies Major Agnitum Avast Software AVG Technologies Avira
Bitdefender Comodo Dr.
</item 19>

<item 20>
Windows Defender
Since Windows 10 Anniversary Update , offline functionality is integrated into the regular Windows Defender program . Mitigated Security vulnerability ( edit )
On 5 May 2017 , Tavis Ormandy , a vulnerability researcher for Google , discovered a security vulnerability in the JavaScript analysis module ( NScript ) of
Microsoft Antimalware Engine ( MsMpEngine ) that impacted Windows Defender , Microsoft Security Essentials and System Center Endpoint Protection . By 8 May 2017
, Microsoft had released a patch to all affected systems . Ars Technica commended Microsoft for its unprecedented patching speed and said that the disaster had
been averted . See also ( edit ) Security and safety features new to Windows Vista References ( edit ) Jump up ^ `` Windows Defender '' . Download Center .
Microsoft . 23 May 2007 . Archived from the original on 29 April 2012 . ^ Jump up to : `` What is Windows Defender ? '' . Computer Hope . Retrieved 31 December
2017 . Jump up ^ Shultz , Greg . `` Windows Defender : Past , present , and future '' . Retrieved 13 June 2017 .
</item 20>
=== END ITEM id=9c6355d5d666dd37 ===

=== ITEM id=2cf6aeca7b9aae2a ===
Gold sentences and facts:
Sentence 0: In 1908 , the first five - day workweek in the United States was instituted by a New England cotton mill so that Jewish workers would not have to work on the Sabbath from sundown Friday to sundown Saturday . In 1926 , Henry Ford began shutting down his automotive factories for all of Saturday and Sunday . In 1929 , the Amalgamated Clothing Workers of America Union was the first union to demand a five - day workweek and receive it . After that , the rest of the United States slowly followed , but it was not until 1940 , when a provision of the 1938 Fair Labor Standards Act mandating a maximum 40 - hour workweek went into effect , that the two - day weekend was adopted nationwide .
  Fact 0.0: In 1908, the first five-day workweek in the United States was instituted by a New England cotton mill.
  Fact 0.1: The New England cotton mill instituted the five-day workweek so that Jewish workers would not have to work on the Sabbath from sundown Friday to sundown Saturday.
  Fact 0.2: In 1926, Henry Ford began shutting down his automotive factories for all of Saturday and Sunday.
  Fact 0.3: In 1929, the Amalgamated Clothing Workers of America Union was the first union to demand a five-day workweek.
  Fact 0.4: In 1929, the Amalgamated Clothing Workers of America Union received a five-day workweek.
  Fact 0.5: After that, the rest of the United States slowly followed.
  Fact 0.6: The two-day weekend was not adopted nationwide until 1940.
  Fact 0.7: The two-day weekend was adopted nationwide in 1940, when a provision of the 1938 Fair Labor Standards Act mandating a maximum 40-hour workweek went into effect.

Retrieved items:
<item 1>
Workweek and weekend
( February 4 , 2010 ) `` Shorter Workweek in a Tough Economy '' Archived November 28 , 2016 , at the Wayback Machine . Wisconsin Employment Law Letter (
hrhero.com ) Jump up ^ Rones et al. ( 1997 ) `` Trends in Hours of Work since the Mid-1970s '' Archived June 24 , 2016 , at the Wayback Machine . Monthly Labor
Review 120 ( 3 ) : 3 -- 12 Jump up ^ Coote , Anna ; Franklin , Jane ; Simms , Andrew ( February 2010 ) . `` 21 hours : Why a shorter working week can help us
all to flourish in the 21st century '' ( PDF ) . London : New Economics Foundation . ISBN 978 - 1 - 904882 - 70 - 1 . Archived from the original ( PDF ) on 9
February 2016 . Retrieved 18 October 2016 . Jump up ^ Stuart , H.
</item 1>

<item 2>
Workweek and weekend
In 2014 , the average workweek was 45.8 hours for men and 37.1 hours for women . Japan ( edit ) The standard business office working week in Japan begins on
Monday and ends on Friday , 40 hours per week . This system became common between 1980 and 2000 . Before then , most workers in Japan worked full - time from
Monday to Friday and a half day on Saturday , 45 -- 48 hours per week . Public schools and facilities ( excluding city offices ) are generally open on Saturdays
for half a day . Mexico ( edit ) Mexico has a 48 - hour work week ( 8 hours × 6 days ) , it is a custom in most industries and trades to work half day on
Saturday . Most public employees work Monday to Friday as well in some office companies . Shops and retailers open on Saturday and Sunday in most large cities .
Mongolia ( edit ) Mongolia has a Monday to Friday working week , with a normal maximum time of 40 hours . Most shops are also open on weekends , many large
retail chains having full opening hours even on Sunday .
</item 2>

<item 3>
Workweek and weekend
^ Jump up to : `` Friday - Saturday weekend in UAE from September '' . Jump up ^ Title 4 , Art . 65 of the UAE Labor Law ,
http://www.mohre.gov.ae/en/labour-law/labour-law.aspx Jump up ^ Gallup , Inc . `` The `` 40 - Hour '' Workweek Is Actually Longer -- by Seven Hours `` .
Gallup.com . Jump up ^ Molisa . `` Ministry of Labour -- Invalids and Social Affairs '' ( PDF ) . Molisa.gov.vn . Jump up ^ Consolidação das Leis do Trabalho :
http://www.planalto.gov.br/ccivil_03/decreto-lei/Del5452.htm Jump up ^ 江 巍 . `` China to implement 2.5 - day weekend this summer '' . www.chinadaily.com.cn .
Retrieved 2016 - 02 - 03 . Jump up ^ `` Legal regulations in the Colombian job market '' . Just Landed . Retrieved 2017 - 06 - 19 . Jump up ^ `` Working hours
'' .
</item 3>

<item 4>
Workweek and weekend
The typical workweek is five days , Sunday to Thursday , with 8.6 hours a day as the standard , with anything beyond that considered overtime . A minority of
jobs operate on a partial six - day Sunday - Friday workweek , with 8 hours of work per day for the first five days and three hours on Friday as the standard
hours before overtime . A six - day workweek with Friday as a partial workday used to be the standard in Israel . Many Israelis work overtime hours , with a
maximum of 12 overtime hours a week permitted by law . Most offices and businesses run on a five - day week , though many stores , post offices , banks , and
schools are open and public transportation runs six days a week . Almost all businesses are closed during Saturday , and most public services except for
emergency services , including almost all public transport , are unavailable on Saturdays . However , some shops , restaurants , cafes , places of entertainment
, and factories are open on Saturdays , and a few bus and share taxi lines are active . Employees who work Saturdays , particularly service industry workers ,
public sector workers , and pilots , are compensated with alternative days off .
</item 4>

<item 5>
Workweek and weekend
Most countries have adopted a two - day weekend , however , the days of the weekend differ according to religious tradition , i.e. either Thursday -- Friday ,
Friday -- Saturday , or Saturday -- Sunday , with the previous evening post-work often considered part of the weekend . Proposals have continued to be put
forward for further reductions in the number of days or hours worked per week , on the basis of predicted social and economic benefits . Contents ( hide ) 1
History 2 Length 3 Around the world 3.1 Australia 3.2 Brazil 3.3 Chile 3.4 China 3.4. 1 Hong Kong 3.5 Colombia 3.6 European Union members 3.6. 1 Austria 3.6. 2
Belgium 3.6. 3 Bulgaria 3.6. 4 Croatia 3.6. 5 Czech Republic 3.6. 6 Denmark 3.6. 7 Estonia 3.6. 8 Finland 3.6. 9 France 3.6. 10 Greece 3.6. 11 Hungary 3.6. 12
Ireland 3.6.
</item 5>

<item 6>
Workweek and weekend
no show Sabbatical Sick leave Time clock Schedules Four - day week Eight - hour day Flextime Overtime Retroactive overtime Shift work Telecommuting Working time
Workweek and weekend Wages and salaries Income bracket Income tax Living wage Maximum wage National average salary World Europe Minimum wage Canada Hong Kong
Europe United States Progressive wage Singapore Overtime rate Paid time off Performance - related pay Salary Salary cap Working poor Benefits Annual leave
Casual Friday Day care Disability insurance Health insurance Life insurance Parental leave Pension Sick leave Take - home vehicle Safety and health Epilepsy and
employment Human factors and ergonomics Industrial noise Karōshi Protective clothing Occupational burnout Occupational disease Occupational exposure limit
Occupational health psychology Occupational injury Occupational stress Repetitive strain injury Sick building syndrome Work accident Occupational fatality
Workers ' compensation Workplace phobia Workplace wellness Equality Affirmative action Equal pay for women Gender pay gap Glass ceiling Infractions Corporate
abuse Accounting scandals Corporate behaviour Corporate crime Control fraud Corporate scandals Discrimination Dress code Employee handbook Employee monitoring
Evaluation Labour law Sexual harassment Sleeping while on duty Wage theft Whistleblower Workplace bullying Workplace harassment Workplace incivility Willingness
Boreout Civil conscription Conscription Dead - end job Extreme careerism Job satisfaction Organizational commitment McJob Refusal of work Slavery
</item 6>

<item 7>
Workweek and weekend
Retail businesses mostly operate Monday through Saturday , with larger establishments being open seven days a week . China ( edit ) In China , there is a five -
day Monday - Friday working week , prior to which work on Saturday was standard . China began the two - day Saturday -- Sunday weekend on May 1 , 1995 . Most
government employees work 5 days a week ( including officials and industrial management ) . Most manufacturing facilities operate on Saturdays as well . However
, most shops , museums , cinemas and commercial establishments open on Saturdays , Sundays and holidays . Banks are also open throughout the weekend and on most
public holidays . During the period of public holidays , swapped holidays are common between the actual holiday and weekend , so a three - day or seven - day
holiday periods are created . The nearby Saturday or Sunday may be changed to a normal working day . For example , on a three - day holiday period , if the
actual holiday falls on a Tuesday , Monday will be swapped as a holiday , and citizens are required to work on the previous Saturday .
</item 7>

<item 8>
Workweek and weekend
Of the remaining 50 % , 23 % have taken steps to reform their 6 - day workweek through such measures as reducing the working week from 6 days to 5.5 days .
United states ( edit ) The standard working week in the United States begins on Monday and ends on Friday , 40 hours per week , with Saturday and Sunday being
weekend days . However , in practice , only 42 % of employees work 40 - hour weeks . The average workweek for full - time employees is 47 hours . Most stores
are open for business on Saturday and often on Sunday as well , except in a few places where prohibited by law ( see Blue law ) . Increasingly , employers are
offering compressed work schedules to employees . Some government and corporate employees now work a 9 / 80 work schedule ( 80 hours over 9 days during a two -
week period ) -- commonly 9 hour days Monday to Thursday , 8 hours on one Friday , and off the following Friday . Jobs in healthcare , law enforcement ,
transportation , retail , and other service positions commonly require employees to work on the weekend or to do shift work .
</item 8>

<item 9>
Workweek and weekend
In 1926 , Henry Ford standardized on a five - day workweek , instead of the prevalent six days , without reducing employees ' pay . Hours worked stabilized at
about 49 per week during the 1920s , and during the Great Depression fell below 40 . During the Depression , President Herbert Hoover called for a reduction in
work hours in lieu of layoffs . Later , President Franklin Roosevelt signed the Fair Labor Standards Act of 1938 , which established a five - day , 40 - hour
workweek for many workers . The proportion of people working very long weeks has since risen , and the full - time employment of women has increased
dramatically . The New Economics Foundation has recommended moving to a 21 - hour standard workweek to address problems with unemployment , high carbon
emissions , low well - being , entrenched inequalities , overworking , family care , and the general lack of free time . The Center for Economic and Policy
Research states that reducing the length of the work week would slow climate change and have other environmental benefits . Around the world ( edit ) (
Countries listed alphabetically . Some countries have Saturday a normal school day .
</item 9>

<item 10>
Workweek and weekend
In some Christian traditions , Sunday is the `` day of rest and worship '' . Jewish Shabbat or Biblical Sabbath lasts from sunset on Friday to the fall of full
darkness on Saturday ; as a result , the weekend in Israel is observed on Friday -- Saturday . Some Muslim - majority countries historically had a Thursday --
Friday or Friday -- Saturday weekend ; however , recently many such countries have shifted from Thursday -- Friday to Friday -- Saturday , or to Saturday --
Sunday . The Christian Sabbath was just one day each week , but the preceding day ( the Jewish Sabbath ) came to be taken as a holiday as well in the twentieth
century . This shift has been accompanied by a reduction in the total number of hours worked per week , following changes in employer expectations . The present
- day concept of the ' week - end ' first arose in the industrial north of Britain in the early part of nineteenth century and was originally a voluntary
arrangement between factory owners and workers allowing Saturday afternoon off from 2pm in agreement that staff would be available for work sober and refreshed
on Monday morning . The Amalgamated Clothing Workers of America Union was the first to successfully demand a five - day work week in 1929 .
</item 10>

<item 11>
Workweek and weekend
1 Soviet Union 3.17 Singapore 3.18 South Africa 3.19 Thailand 3.20 United States 3.21 Vietnam 4 See also 5 References History ( edit ) Part of a series on
Organised labour Labour movement ( show ) Timeline New Unionism Proletariat Social Movement Unionism Socialism Syndicalism Anarcho - syndicalism Labour rights (
hide ) Child labour Eight - hour day Five - day work week Annual leave Collective bargaining Minimum wage Occupational safety and health Trade unions ( show )
Trade unions by country Trade union federations International comparisons ITUC IWA WFTU Strike action ( show ) Chronological list of strikes General strike
Secondary action Sitdown strike Work - to - rule Labour parties ( show ) Australian British Dutch Irish Israeli New Zealand Norwegian List of Labour parties
Academic disciplines ( show ) Industrial relations Labour economics Labour history Labour law This section needs expansion . You can help by adding to it . (
September 2013 ) A continuous seven - day cycle that runs throughout history paying no attention whatsoever to the phases of the moon , having a fixed day of
rest , was probably first practiced in Judaism , dated to the 6th century BC at the latest .
</item 11>

<item 12>
Workweek and weekend
The Sydney Morning Herald . Retrieved 10 June 2017 . ^ Jump up to : Witold Rybczynski ( August 1991 ) . `` Waiting for the Weekend '' . The Atlantic . pp. 35 --
52 . Jump up ^ Sahadi , Jeanne ( 2007 - 06 - 07 ) . `` 22 % of workers work more than 48 hours a week , study finds -- Jun. 7 , 2007 '' . Money.cnn.com .
Retrieved 2016 - 09 - 10 . Jump up ^ Gapminder Foundation ( 2011 ) `` Gapminder World '' graph of working hours per week plotted against purchasing power - and
inflation - adjusted GDP per capita over time Archived November 27 , 2016 , at the Wayback Machine . gapminder.org ^ Jump up to : Hunnicutt , B.K. ( 1984 ) ``
The End of Shorter Hours '' Archived March 21 , 2015 , at the Wayback Machine . Labor History 25 : 373 -- 404 ^ Jump up to : Lombardo , C.N.
</item 12>

<item 13>
Workweek and weekend
In 1908 , the first five - day workweek in the United States was instituted by a New England cotton mill so that Jewish workers would not have to work on the
Sabbath from sundown Friday to sundown Saturday . In 1926 , Henry Ford began shutting down his automotive factories for all of Saturday and Sunday . In 1929 ,
the Amalgamated Clothing Workers of America Union was the first union to demand a five - day workweek and receive it . After that , the rest of the United
States slowly followed , but it was not until 1940 , when a provision of the 1938 Fair Labor Standards Act mandating a maximum 40 - hour workweek went into
effect , that the two - day weekend was adopted nationwide . Over the succeeding decades , particularly in the 1940s , 1950s , and 1960s , an increasing number
of countries adopted either a Friday -- Saturday or Saturday -- Sunday weekend to harmonize with international markets .
</item 13>

<item 14>
Workweek and weekend
Vietnam ( edit ) Vietnam has a standard 48 - hour six - day workweek . Monday to Friday are full workdays and Saturday is a partial day . Work typically begins
at 8 : 00 AM and lasts until 5 : 00 PM from Monday to Friday and until 12 : 00 PM on Saturdays . This includes a one - hour lunch break . Government offices and
banks follow a five - day workweek from Monday to Friday ... See also ( edit ) Organized labour portal Feria Labour and employment law Long weekend Business day
Calendar day Days of the week Shopping hours Saint Monday ( precursor of modern weekend ) TGIF Waiting for the Weekend Working time -- how much time people
spend working in a day , week , or year Work -- life balance References ( edit ) ^ Jump up to : http://www.etymonline.com/index.php?term=weekend ^ Jump up to :
Waiting for the Weekend , Witold Rybzinski , 1991 Jump up ^ Eviatar Zerubavel ( 1989 - 03 - 15 ) . The Seven Day Circle : The History and Meaning of the Week .
University of Chicago Press .
</item 14>

<item 15>
Workweek and weekend
Singapore ( edit ) In Singapore the common working week is 5 - day work week , which runs from Monday to Friday beginning 8 : 30 a.m. and end at 5 p.m. -- 6
p.m. Some companies work a half day on Saturdays . Shops , supermarkets and malls are open seven days a week and on most public holidays . South Africa ( edit )
In South Africa the working week traditionally was Monday to Friday with a half - day on Saturday and Sunday a public holiday . However , since 2013 there have
been changes to the working week concept based on more than one variation . The week can be 5 days of work , or more . The maximum number of hours someone can
work in a week remains 45 . Thailand ( edit ) In Thailand the working week is Monday to Saturday for a maximum of 44 to 48 hours per week ( Saturday can be a
half or full day ) . However , government offices and some private companies have modernised through enacting the American and European standard of working
Monday through Friday . Currently , 50 % of the luxury beach resorts in Phuket have a five - day working week .
</item 15>

<item 16>
Workweek and weekend
In Ancient Rome , every eight days there was a nundinae . It was a market day , during which children were exempted from school and plebs ceased from work in
the field and came to the city to sell the produce of their labor or practice religious rites. . The French Revolutionary Calendar had ten - day weeks ( called
décades ) and allowed décadi , one out of the ten days , as a leisure day . In cultures with a four - day week , the three Sabbaths derives from the culture 's
main religious tradition : Friday ( Muslim ) , Saturday ( Jewish ) , and Sunday ( Christian ) . The present - day concept of the relatively longer ' week - end
' first arose in the industrial north of Britain in the early part of nineteenth century and was originally a voluntary arrangement between factory owners and
workers allowing Saturday afternoon off from 2pm in agreement that staff would be available for work sober and refreshed on Monday morning . The Oxford English
Dictionary traces the first use of the term weekend to the British magazine Notes and Queries in 1879 .
</item 16>

<item 17>
Workweek and weekend
See One fixed day off and one flexible rest day policy . Tanzania 40 Monday -- Friday 9 Togo 40 Monday -- Friday 8 Thailand 40 Monday -- Friday 8 Trinidad and
Tobago 40 Monday -- Friday 8 Tunisia 40 Monday -- Friday 8 Turkey 45 Monday -- Friday 9 Ukraine 40 Monday -- Friday 8 United Arab Emirates 40 - 45 ( 30 during
Ramadan ) Sunday -- Thursday ( since September 2006 ) 8 to 9 ( regular hours minus 2 hours during Ramadan for all employees ) United Kingdom 40 Monday -- Friday
8 United States 40 Monday -- Friday 8 Uganda 48 Monday -- Saturday 8 Vietnam 40 Monday -- Friday 8 Yemen 40 Sunday -- Thursday 8 Congo , Democratic Republic of
40 Monday -- Friday 8 Zambia 40 Monday -- Friday 8 Zimbabwe 40 Monday -- Friday 8 ; Most people work half a day on Saturday Australia ( edit ) In Australia the
working week begins on Monday and terminates on Friday . An eight - hour working day is the norm .
</item 17>

<item 18>
Workweek and weekend
A number of provinces and municipalities across China , including Hebei , Jiangxi and Chongqing , have issued new policies , calling on companies to create 2.5
- day weekends . Under the plan , government institutions , state - owned companies , joint - ventures and privately held companies are to be given incentives
to allow their workers to take off at noon on Friday before coming back to the office on Monday . Hong Kong ( edit ) In Hong Kong , a typical working week for
local enterprises begins on Monday and ends at 1pm on Saturday , although most employees have alternate Saturdays off . After the introduction of the five - day
working week for the majority of government departments in 2006 , most multinational enterprises and large local companies followed suit , extended the working
day from 9am to 6pm so as to adopt a five - day work week . Despite the aforementioned official hours , many employees work overtime , and in the case of the
financial industry in particular , working 12 - hour days on a chronic basis is not uncommon . Most commercial establishments in the retail sector such as
restaurants , shops and cinemas , as well as public venues such as museums and libraries are open on Saturdays , Sundays and most public holidays .
</item 18>

<item 19>
Workweek and weekend
Retrieved 18 October 2016 . Jump up ^ Stuart , H. ( January 7 , 2012 ) `` Cut the working week to a maximum of 20 hours , urge top economists '' Archived
November 20 , 2012 , at the Wayback Machine . The Guardian Jump up ^ Schachter , H. ( February 10 , 2012 ) `` Save the world with a 3 - day work week ''
Archived May 5 , 2016 , at the Wayback Machine . Globe and Mail Jump up ^ Baker , D. ( January 27 , 2009 ) `` Pass the stimulus -- then help shorten the work
week '' Archived March 4 , 2016 , at the Wayback Machine . New York Daily News Jump up ^ Abate , T. ( July 11 , 2010 ) `` Get to Work : Want more jobs ? Shorten
the workweek '' Archived July 12 , 2010 , at the Wayback Machine .
</item 19>

<item 20>
Workweek and weekend
A series of workweek reforms in the mid-to - late 2000s and early 2010s brought much of the Arab World in synchronization with the majority of countries around
the world , in terms of working hours , the length of the workweek , and the days of the weekend . The International Labour Organization ( ILO ) currently
defines a workweek exceeding 48 hours as excessive . A 2007 study by the ILO found that at least 614.2 million people around the world were working excessive
hours . Length ( edit ) This day planner chart ( which can be used for any months ) shows the workweek days as white boxes and the weekend days as light blue -
coloured boxes . Actual workweek lengths have been falling in the developed world . Every reduction of the length of the workweek has been accompanied by an
increase in real per - capita income . In the United States , the workweek length reduced slowly from before the Civil War to the turn of the 20th century . A
rapid reduction took place from 1900 to 1920 , especially between 1913 and 1919 , when weekly hours fell by about eight percent .
</item 20>
=== END ITEM id=2cf6aeca7b9aae2a ===
