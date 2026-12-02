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

=== ITEM id=93719457e6d1ab46 ===
Gold sentences and facts:
Sentence 0: Although Surface Pro 4 is backward compatible with Type Cover accessory of Surface Pro 3 , an attachable keyboard which doubles as a screen protector , the Surface Pro 4 Type Cover has been announced with and without a fingerprint ID sensor . The new Type Cover is thinner and lighter than its predecessor , has improved magnetic stability for lap use , a mechanical keyboard with improved key spacing , as well as a larger touchpad .
  Fact 0.0: Surface Pro 4 is backward compatible with the Type Cover accessory of Surface Pro 3.
  Fact 0.1: The Type Cover is an attachable keyboard that doubles as a screen protector.
  Fact 0.2: The Surface Pro 4 Type Cover has been announced with a fingerprint ID sensor.
  Fact 0.3: The Surface Pro 4 Type Cover has been announced without a fingerprint ID sensor.
  Fact 0.4: The new Type Cover is thinner than its predecessor.
  Fact 0.5: The new Type Cover is lighter than its predecessor.
  Fact 0.6: The new Type Cover has improved magnetic stability for lap use.
  Fact 0.7: The new Type Cover has a mechanical keyboard with improved key spacing.
  Fact 0.8: The new Type Cover has a larger touchpad.

Retrieved items:
<item 1>
Surface Pro 4
Surface Pro 4 - wikipedia Surface Pro 4 Jump to : navigation , search Surface Pro 4 Developer Microsoft Product family Surface Type 2 - in - 1 detachable
Generation 4th Release date October 26 , 2015 Introductory price $899 ( £ 749 ) Operating system Windows 10 Pro CPU Intel Skylake low - voltage dual - core : m3
- 6Y30 900 MHz up to 2.2 GHz , 4 MB cache , 4.5 W i5 - 6300U 2.4 up to 3.0 GHz , 3 MB cache , 15 W i7 - 6650U 2.2 up to 3.4 GHz , 4 MB cache , 15 W Memory 4 GB
, 8 GB , or 16 GB Storage PCI - Express SSD : 128 GB , 256 GB , 512 GB , or 1 TB Display 12.
</item 1>

<item 2>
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
</item 2>

<item 3>
Surface Pro 4
Jump up ^ `` ARK Intel Core i5 Specifications '' . Jump up ^ `` ARK Intel Core i7 Specifications '' . ^ Jump up to : `` Surface Pro 4 -- Power Through Your Day
'' . October 6 , 2015 . Jump up ^ Surface Pro 5 release date , news and rumors Jump up ^ Microsoft Unveils the Surface Pro 4 With a 12.3 - inch Display Jump up
^ Surface Pro 4 , Surface Book ' sleep ' fix coming soon ( early 2016 ) Jump up ^ Microsoft Patches Surface Book And Surface Pro 4 Sleep Issue Jump up ^ ``
Surface Pro 4 tablet models '' . November 5 , 2015 . Jump up ^ Heslip , Ken ( 6 October 2015 ) . `` Microsoft 's new Surface Pen now available for pre-order ''
. WinBeta . Jump up ^ Guim , Mark ( 22 October 2015 ) . `` 3 essential shortcuts you should know for the new Surface Pen '' . Windows Central . Jump up ^
Coppock , Mark ( 16 December 2015 ) .
</item 3>

<item 4>
Surface Pro 4
Microsoft subsequently developed a fix that was made available on February 17 , 2016 . Features ( edit ) Hardware ( edit ) The Surface Pro 4 is the same size as
the Surface Pro 3 , but has a thinner screen bezel which allows for a display of a slightly greater size of 12.3 inches ( 31 cm ) . The screen resolution is
also greater than the Surface Pro 3 's , at 2736x1824 at 267 PPI , with the same aspect ratio of 3 : 2 and 10 - point multi-touch . The chassis is 0.03 inches (
0.76 mm ) thinner and 0.03 pounds ( 14 g ) lighter than the Surface Pro 3 . The cooling system of the 2 - in - 1 has been redesigned and dubbed hybrid liquid
cooling system . It includes heat pipes with a flowing liquid , which is meant to avoid the use of the internal fan when the device is used for less demanding
tasks such as web browsing .
</item 4>

<item 5>
Surface Pro 4
`` Surface Pro 4 review : Yes , it can really replace your laptop '' . Engadget.com . Retrieved 13 November 2015 . Jump up ^ Davies , Chris ( 21 October 2015 )
. `` Surface Pro 4 Review '' . SlashGear.com . Retrieved 13 November 2015 . Jump up ^ Osborne , Joe ( 8 November 2015 ) . `` Microsoft Surface Pro 4 review '' .
TechRadar.com . Retrieved 17 November 2015 .
</item 5>

<item 6>
Surface Pro 4
( hide ) Surface Pro 4 Configuration Options Price Tier ( USD ) CPU Integrated GPU RAM Internal Storage 899 Intel Core m3 - 6Y30 ( 0.9 to 2.2 GHz ) HD 515 4 GB
128 GB 999 Intel Core i5 - 6300U ( 2.4 to 3.0 GHz ) HD 520 1299 8 GB 256 GB 1499 16 GB 1699 8 GB 512 GB 1899 16 GB 1599 Intel Core i7 - 6650U ( 2.2 to 3.4 GHz )
Iris 540 8 GB 256 GB 1799 16 GB 2199 512 GB 2699 1 TB Software ( edit ) All Surface Pro 4 models come with a 64 - bit version of Windows 10 Pro and a Microsoft
Office 30 - day trial . Windows 10 comes pre-installed with Mail , Calendar , People , Xbox ( app ) , Photos , Movies and TV , Groove , and Microsoft Edge .
With Windows 10 the Tablet mode is available when the Type Cover is detached from the device .
</item 6>

<item 7>
Surface Pro 4
Although Surface Pro 4 is backward compatible with Type Cover accessory of Surface Pro 3 , an attachable keyboard which doubles as a screen protector , the
Surface Pro 4 Type Cover has been announced with and without a fingerprint ID sensor . The new Type Cover is thinner and lighter than its predecessor , has
improved magnetic stability for lap use , a mechanical keyboard with improved key spacing , as well as a larger touchpad . An updated version of Surface Pen is
included with the Surface Pro 4 , which has 1024 levels of pressure sensitivity and is heavier with a rubberized tip . However , the new pen has only one button
on the side rather than the previous pen 's two . There is a eraser on the end that doubles as a button , which may perform different tasks , like opening the
OneNote app or activating Cortana , and can be customized using the Surface App . Issues ( edit ) The Surface Pro 4 is known to have wide spread flicker issues
with the display named as Flickergate after the independent website flickergate.com which was sat up by the affected users after getting no fix from Microsoft .
</item 7>

<item 8>
Surface Pro 4
With Windows 10 the Tablet mode is available when the Type Cover is detached from the device . In this mode , all windows are opened full - screen and the
interface becomes more touch - centric . The device also has a Windows Hello - compatible camera . It combines the use of a regular and infrared cameras to
authenticate the user . Accessories ( edit ) The Surface Pro 4 is backward compatible with all accessories of its predecessor . At the Windows 10 Devices Event
on 6 October , 2015 , alongside new Surface 2 - in - 1s , new accessories were announced . The Surface Dock is a redesigned docking accessory in a brick form
factor . It is compatible with all past and future Surface models with a SurfaceConnect side port , previously used to connect a wall charger or Docking Station
accessory : Surface Pro 3 , 4 and Surface Book . The Surface Dock will have 2 Mini DisplayPorts , 1 Gigabit Ethernet , 4 USB 3.0 , and 1 audio out ports .
</item 8>

<item 9>
Surface Pro 4
com LinkedIn LinkExchange Lionhead Studios Maluuba Massive Incorporated Mobile Data Labs Mojang Nokia Devices and Services Onfolio Pando Networks Perceptive
Pixel PlaceWare Powerset ProClarity Rare Revolution Analytics ScreenTonic Secure Islands Simplygon Skype Sunrise Atelier SwiftKey Winternals Software Teleo
Telekinesys Research Tellme Networks Twisted Pixel Games Vermeer Technologies Visio Corporation Vivaty VoloMetrix VXtreme WebTV Networks Xamarin Yammer Yupi
Portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Surface_Pro_4&oldid=823914317 '' Categories : Microsoft Surface Tablet computers introduced
in 2015 2 - in - 1 PCs Talk Contents About Wikipedia فارسی 한국어 Türkçe 中文 Edit links This page was last edited on 4 February 2018 , at 05 : 05 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 9>

<item 10>
Surface Pro 4
TechRadar.com . Retrieved 17 November 2015 . Preceded by Surface Pro 3 Surface Pro 4 4th generation Succeeded by Surface Pro ( 2017 ) Windows - powered tablet
computers and 2 - in - 1 PCs Windows 10 available Acer Iconia Tab W500 Iconia Tab W510 Iconia W700 Asus Transformer VivoTab Dell XPS 12 HP Envy X2 Lenovo
IdeaPad Yoga 11S Yoga 13 Lynx ThinkPad ThinkPad Helix ThinkPad Tablet 2 ThinkPad 8 ThinkPad 10 ThinkPad Yoga Microsoft Surface Pro Surface Pro 2 Surface Pro 3
Surface 3 Surface Pro 4 Surface Book Surface Pro ( 5th generation ) Surface Book 2 Samsung Ativ Ativ Q Galaxy TabPro S Galaxy Book Huawei MateBook Windows RT
Asus VivoTab RT Dell XPS 10 Lenovo IdeaPad Yoga 11 Nokia Lumia 2520 Surface Surface 2 Samsung Ativ Tab Microsoft History Outline People Founders Bill Gates Paul
Allen Board of directors John W.
</item 10>

<item 11>
Surface Pro 4
Thompson ( Chairman ) Satya Nadella ( CEO ) Dina Dublon Maria Klawe David Marquardt Charles Noski Helmut Panke Mason Morfit John W. Stanton Senior leadership
team Satya Nadella ( CEO ) Scott Guthrie Amy Hood ( CFO ) Terry Myerson Harry Shum Phil Spencer Corporate VPs Gabe Aul ( VP ) Joe Belfiore Richard Rashid ( SVP
) S. Somasegar ( SVP ) Divisions Engineering groups Mobile Skype unit Digital Crimes Unit Garage Press Research Studios . NET Foundation Outercurve Foundation
Estates Microsoft Redmond campus Microsoft Talo Microsoft Algeria Microsoft Egypt Microsoft India Microsoft Japan Product families Operating systems Windows
Software Office Servers Visual Studio Hardware HoloLens Surface Xbox Web properties Azure Bing Channel 9 CodePlex Developer Network MSN Mixer Office.com
OneDrive Outlook.com Store TechNet Conferences Build Inspire MIX PDC TechEd WinHEC Campaigns Where do you want to go today ?
</item 11>

<item 12>
Surface Pro 4
designed , developed , marketed , and produced by Microsoft . The Surface Pro 4 was announced on October 6 , 2015 alongside the Surface Book . In the U.S. and
Canada , the Surface Pro 4 was released on October 26 , 2015 . The Surface Pro 4 is an update over its predecessor , featuring Skylake CPUs , more RAM and SSD
options and a 12.3 - inch display with a greater resolution . At the same time , the device is compatible with most of its predecessor 's accessories . Contents
( hide ) 1 History 2 Features 2.1 Hardware 2.2 Software 2.3 Accessories 3 Issues 4 Reception 5 Timeline 6 References History ( edit ) The Surface Pro 4 was
announced on October 6 , 2015 alongside the Surface Book . Both devices were available for pre-order the following day and available for customers beginning on
October 26 , 2015 . The device initially exhibited failure to sleep properly , which drained the battery very quickly . Microsoft subsequently developed a fix
that was made available on February 17 , 2016 .
</item 12>

<item 13>
Surface Pro 4
( 1994 ) Champagne ( 2002 ) Mojave Experiment ( 2006 ) I 'm a PC ( 2008 ) Scroogled ( 2012 ) Criticism Bundling of Microsoft Windows Clippy iLoo Internet
Explorer Microsoft Bob _NSAKEY Windows XP Vista 10 Litigation Alcatel - Lucent v. Microsoft Apple v. Microsoft European Union Microsoft competition case
Microsoft v. Lindows Microsoft vs. MikeRoweSoft Microsoft v. Shah United States v. Microsoft ( 2001 antitrust case ) Microsoft Ireland case Acquisitions
6Wunderkinder Altamira Software AltspaceVR aQuantive Azyxxi The Blue Ribbon SoundWorks Beam Bungie Calista Technologies Colloquis Connectix Consumers Software
Danger Farecast FASA Studio Fast Search & Transfer Firefly Forethought GIANT Company Software GreenButton Groove Networks High Heat Major League Baseball
Hotmail Jellyfish.
</item 13>

<item 14>
Surface Pro 4
All Surface Pro 4 models feature 6th - generation Skylake Intel Core processors -- m3 , i5 or i7 -- which are more powerful and run cooler over its Intel Core
Haswell predecessors found in the Surface Pro 3 and 2 . The maximum clock rate of the most powerful CPU option ( i7 - 6650U ) is also greater at 2.2 GHz , with
up to 3.4 GHz in the Turbo Boost mode . The m3 - powered model is completely fanless . RAM and SSD options available are 4 , 8 , 16 GB and 128 , 256 , 512 ,
1024 GB respectively ; the top options are two times as capacious compared to top options of the Surface Pro 4 's two recent predecessors .
</item 14>

<item 15>
Windows Defender
NET Framework Universal Windows Platform Windows Mixed Reality Windows Runtime WinUSB Games Solitaire Collection Discontinued Games 3D Pinball Chess Titans
FreeCell Hearts InkBall Hold ' Em Purble Place Reversi Spider Solitaire Solitaire Tinker Apps ActiveMovie Anytime Upgrade Address Book Backup and Restore
Cardfile CardSpace Contacts Desktop Gadgets Diagnostics DriveSpace DVD Maker Easy Transfer Fax File Manager Food & Drink Help and Support Center Health &
Fitness HyperTerminal Internet Explorer Journal Media Center Meeting Space Messaging Messenger Mobile Device Center Movie Maker MSN Dial - up NetMeeting
NTBackup Outlook Express Travel Photo Gallery Photo Viewer Program Manager Steps Recorder WinHelp Write Others ScanDisk File Protection Media Control Interface
Next - Generation Secure Computing Base POSIX subsystem Interix Video for Windows Windows SideShow Windows Services for UNIX Windows System Assessment Tool
WinFS Spun off to Microsoft Store DVD Player Hover ! Mahjong Minesweeper Antivirus software Companies Major Agnitum Avast Software AVG Technologies Avira
Bitdefender Comodo Dr.
</item 15>

<item 16>
Surface Pro 4
256 GB , 512 GB , or 1 TB Display 12.3 inches ( 31 cm ) 2736x1824 ( 267ppi ) PixelSense display with 3 : 2 aspect ratio Graphics m3 : Intel HD graphics 515 i5 :
Intel HD graphics 520 i7 : Intel Iris 540 graphics 292.1 millimetres ( 11.50 in ) ( width ) 201.42 millimetres ( 7.930 in ) ( height ) 8.45 millimetres ( 0.333
in ) ( depth ) Weight m3 : 766 grams ( 1.689 lb ) i5 : 786 grams ( 1.733 lb ) i7 : 786 grams ( 1.733 lb ) Predecessor Surface Pro 3 Successor Surface Pro ( 5th
generation ) This article is part of a series on the Microsoft Surface Surface Surface Pro Pro 2 Pro 3 Pro 4 Pro ( 2017 ) Surface Book Surface Laptop Surface
Studio Surface Hub Accessories Surface Pen Covers Dock Dial The Surface Pro 4 is the fourth - generation Surface - series 2 - in - 1 detachable , designed ,
developed ,
</item 16>

<item 17>
Surface Pro 4
Jump up ^ Coppock , Mark ( 16 December 2015 ) . `` You can now customize the Surface Pen buttons on your Surface Book and Surface Pro '' . WinBeta . Jump up ^
Microsoft has no response to Surface Pro 4 screen flickers Computerworld Jump up ^ `` Surface Pro 4 owners are putting their tablets in freezers to fix screen
flickering issues # flickergate '' . The Verge . Retrieved 2018 - 02 - 02 . Jump up ^ `` We are 1800 + customers who lost $2.8 + Millions due to faulty /
defective Microsoft Surface Pro 4 devices '' . Flicker Gate . Retrieved 2018 - 02 - 02 . Jump up ^ `` $14 bn tax hit , Surface Pro screens keep dying -- but it
's not all good news at Microsoft '' . Retrieved 2018 - 02 - 02 . Jump up ^ Microsoft promises fixes for several long - standing Surface problems Computerworld
Jump up ^ Devindra , Hardawar ( 21 November 2015 ) .
</item 17>

<item 18>
Surface Pro 4
Microsoft 's spokesperson acknowledged the issue stating : `` We are aware that some customers have experienced a screen flicker on Surface Pro 4 and are
monitoring the situation closely . Customers impacted by this should contact Microsoft support . '' Microsoft has stated that bad batteries , pens and Type
Covers may be repaired under warranty . Reception ( edit ) The Surface Pro 4 received generally positive reviews from technology critics . Most praise a sharper
and larger display compared to the one found in the predecessor , redesigned cooling system , improved technical specifications , and an improved Type Cover .
The common disadvantages found by reviewers were that the Type Cover is still a separate purchase , the relatively modest performance of the Intel Core m3 chip
, and modest battery life . Timeline ( edit ) Source : Microsoft Devices Blog References ( edit ) Jump up ^ `` Microsoft Surface Pro 4 announced with new
Surface Pen , starts at $899 '' . The Verge . Jump up ^ `` Here are the details of the Surface Book and Surface Pro 4 chips , and why they matter '' . Jump up ^
`` ARK Intel Core m3 Specifications '' . Jump up ^ `` ARK Intel Core i5 Specifications '' .
</item 18>

<item 19>
Surface Pro 4
The common traits , inherited from the previous generation device , are a continuous kickstand , magnesium casing with a silver - colored back side , 802.11 a /
b / g / n / ac Wi - Fi radio , Bluetooth 4.0 Low Energy , full - size USB 3.0 port , microSD card reader , headset jack , Mini DisplayPort , Cover Port , and a
renamed SurfaceConnect , a port on the side to connect a wall charger , Docking Station or Surface Dock accessories .
</item 19>

<item 20>
macOS
Calculator Calendar Chess Contacts Dashboard Dictionary DVD Player FaceTime Finder Game Center Grapher iTunes ( version history ) Launchpad Mac App Store Mail
Messages Notes Notification Center Photo Booth Photos Preview QuickTime Reminders Safari ( version history ) Stickies TextEdit Time Machine Discontinued Front
Row iChat iPhoto iSync Sherlock Utilities Activity Monitor AirPort Utility AppleScript Editor Archive Utility Audio MIDI Setup Bluetooth File Exchange Boot Camp
ColorSync Configurator Console Crash Reporter DigitalColor Meter Directory Utility DiskImageMounter Disk Utility Font Book Grab Help Viewer Image Capture
Installer Keychain Access Migration Assistant Network Utility ODBC Administrator Screen Sharing System Preferences System Information Terminal Universal Access
VoiceOver Discontinued Software Update Remote Install Mac OS X Technology and user interface AirDrop Apple File System Apple menu Apple Push Notification
Service AppleScript Aqua Audio Units Bonjour CloudKit Cocoa ColorSync Command key Core Animation Core Audio Core Data Core Foundation Core Image Core OpenGL
Core Text Core Video CUPS Cover Flow Darwin Dock FileVault Fonts Gatekeeper Grand Central Dispatch icns iCloud Inkwell I / O Kit Kernel panic Keychain launchd
Mach - O Menu extra Metal Mission Control OpenCL Option key Preference Pane Property list Quartz QuickTime Quick Look Smart Folders Speakable items Spotlight
Stacks System Integrity Protection Uniform Type Identifier Universal binary WebKit XNU
</item 20>
=== END ITEM id=93719457e6d1ab46 ===

=== ITEM id=b4ba546dbb6408ad ===
Gold sentences and facts:
Sentence 0: The Proud Family is a soundtrack album for the show of the same name . A combination of both original tunes by the characters in the show , popular hits by popular music artists such as Alicia Keys , Jhené Aiko , India Arie , and Solange Knowles & Destiny 's Child ( who perform the theme song ) , and classic soul music from artists such as Aretha Franklin and The O'Jays .
  Fact 0.0: The Proud Family is a soundtrack album.
  Fact 0.1: The Proud Family soundtrack album is for the show of the same name.
  Fact 0.2: The album combines original tunes by the characters in the show.
  Fact 0.3: The album combines popular hits by popular music artists such as Alicia Keys, Jhené Aiko, India Arie, and Solange Knowles & Destiny's Child.
  Fact 0.4: Solange Knowles & Destiny's Child perform the theme song.
  Fact 0.5: The album combines classic soul music from artists such as Aretha Franklin and The O'Jays.

Retrieved items:
<item 1>
The Partridge Family
Actor David Cassidy sang lead on most of the records , and actor Shirley Jones can be heard on a few . But the other voices and all the instruments were
recorded by session musicians . The Partridge Family 's instrumental sound was provided by musicians informally known as The Wrecking Crew , who did many of the
pop hits of the day attributed to other performers . The actors pretended to play their instruments . None of the actors sang background ; they lip - synched to
recorded singing by The Love Generation , AKA The Ron Hicklin Singers , composed of brothers John and Tom Bahler , Jackie Ward ( who as Robin Ward had a # 14
hit `` Wonderful Summer '' on Dot Records in 1963 ) , and Ron Hicklin . Actor David Cassidy was originally to lip sync with the rest of the cast , but convinced
Farrell that he could sing and was allowed to join the studio ensemble as the lead singer . He and his step - mother , Shirley , are the only two show actors
allowed to sing for recording . The Partridge Family theme song , produced by Rogers , was shown over opening credits . More than one song was used as the theme
song .
</item 1>

<item 2>
NBC Sunday Night Football
A new Underwood - sung theme known as `` Oh , Sunday Night '' , which takes elements from her 2014 duet hit with Miranda Lambert , `` Somethin ' Bad '' ,
premiered with the opening game of the 2016 season on September 11 . For NBC 's coverage of Thursday Night Football , a capella group Pentatonix sings the
opening theme song called `` Weekend Go . '' The song is a reworked version of their original song `` Sing . '' NBC also used the `` TNF '' main theme music
called `` Ca n't Hold Us Down , '' performed by members of the Broadway orchestra for Hamilton . Show opening ( edit ) The song is at the centerpiece of the
opening montage , which has changed several times over the years . Underwood 's music has always played in the background over the official welcome after the
opening is completed and the teams take the field . 2006 ( edit ) For the first season , Pink appeared to sing from the top of a skyscraper as a helicopter
zoomed down on a city skyline with enlarged players Shaun Alexander , LaDainian Tomlinson and Tom Brady and the field , the results of computer - generated
imagery .
</item 2>

<item 3>
*The Partridge Family* was an ABC musical sitcom starring Shirley Jones as a widowed mother and David Cassidy as her eldest child. Together with her five
children, she launched a music career. The single-camera series, produced by Screen Gems Television, ran for 25 minutes per episode from September 25, 1970, to
March 23, 1974, with monaural audio. Related shows included *Getting Together*, *Goober and the Ghost Chasers*, and *
</item 3>

<item 4>
*The Partridge Family* was an American musical sitcom that aired on ABC from 1970 to 1974. Set in California, it centered on a fictional family and musical
group. The series was associated with Bell Records, based on singers and musicians, and later adapted into comics.
</item 4>

<item 5>
The Proud Family (soundtrack)
The Proud Family ( soundtrack ) - Wikipedia The Proud Family ( soundtrack ) Jump to : navigation , search This article does not cite any sources . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( December 2009 ) ( Learn how and when to
remove this template message ) The Proud Family Soundtrack album by Various Artists Released April 20 , 2004 August 16 , 2005 ( Re-release ) Genre Soul , hip
hop , hip hop soul Label Walt Disney The Proud Family is a soundtrack album for the show of the same name . A combination of both original tunes by the
characters in the show , popular hits by popular music artists such as Alicia Keys , Jhené Aiko , India Arie , and Solange Knowles & Destiny 's Child ( who
perform the theme song ) , and classic soul music from artists such as Aretha Franklin and The O'Jays . References ( edit ) This soundtrack - related article is
a stub . You can help Wikipedia by expanding it .
</item 5>

<item 6>
The Proud Family (soundtrack)
You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=The_Proud_Family_(soundtrack)&oldid=638462881 ''
Categories : Television animation soundtracks 2004 soundtracks Hip hop soundtracks Soul soundtracks Walt Disney Records soundtracks Soundtrack stubs Hidden
categories : Articles lacking sources from December 2009 All articles lacking sources Articles with hAudio microformats Music infoboxes with deprecated
parameters All stub articles Talk About Wikipedia Add links This page was last edited on 17 December 2014 , at 07 : 09 . Text is available under the Creative
Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a
registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 6>

<item 7>
NBC Sunday Night Football
Singer Pink sang the theme song for the broadcast in 2006 , a reworking of the Joan Jett song `` I Hate Myself for Loving You '' retitled `` Waiting All Day for
Sunday Night '' . Several alternative versions were used throughout the season , substituting different lyrics when appropriate ( such as `` Waiting All Year
For Opening Night '' ) . In 2007 , country singer Faith Hill replaced Pink as the singer of the opening theme , and a new arrangement of the Joan Jett song
coincided with her debut . The Faith Hill intro , in particular , was not without criticism and parody . The intro was lampooned in the October 9 , 2010 episode
of Saturday Night Live , with host Jane Lynch as Hill ( with Jason Sudeikis as Al Michaels and Bill Hader as Cris Collinsworth ) . In the 30 Rock episode ``
Season 4 '' , the character of Jenna Maroney ( Jane Krakowski ) sings what appears to be an allusion to the Faith Hill intro for NBC 's fictional Tennis Night
in America program .
</item 7>

<item 8>
The Partridge Family
L-R : Shirley Jones , Jeremy Gelbwaks , Suzanne Crough , Susan Dey , Danny Bonaduce and David Cassidy In the pilot episode , a group of musical siblings in the
fictitious city of San Pueblo , California ( said to be `` 40 miles from Napa County '' in episode 24 , A Partridge By Any Other Name ) convinces their widowed
mother , bank teller Shirley Partridge , to help them out by singing as they record a pop song in their garage . Through the efforts of precocious 10 - year -
old Danny they find a manager , Reuben Kincaid , who helps make the song a Top 40 hit . After more persuading , Shirley agrees that the family can go on tour .
They acquire an old school bus , a 1957 Chevrolet Series 6800 Superior , for touring , paint it with Mondrian - inspired patterns , and head to Las Vegas ,
Nevada for their first live gig at Caesars Palace . Subsequent episodes usually feature the band performing in various venues or in their garage . The shows
often contrast suburban life with the adventures of a show - business family on the road .
</item 8>

<item 9>
You'll Never Find Another Love Like Mine
in which Lou Rawls himself sings it to Damon Wayans during a colonoscopy , That ' 70s Show ( 1998 -- 2006 ) , South Park ( 1997 -- ) , Two and a Half Men ( 2003
-- 2015 ) , and Psych ( 2006 -- 2014 ) . The song could also be heard in an episode of The Proud Family , where Lou Rawls sings and dances with Penny Proud . In
addition , it was performed by the singer in doll form in an Action League Now ! segment on KaBlam ! . The song `` If You Could Love Me '' by Edwyn Collins uses
many of the same chords , and has a similar sound . Rocco DiSpirito and Karina Smirnoff also danced the rumba to this song in week 2 of season 7 of Dancing with
the Stars .
</item 9>

<item 10>
The excerpts cover Charlotte radio duo John Boy and Billy; John’s Incredible Pizza Company; *Harper Valley PTA*; and *The Partridge Family*, including its cast,
music, spin-off, and awards. They summarize *The Proud Family* soundtrack and Seinfeld’s “The Chinese Restaurant” (1991), in which Jerry, George, and Elaine
wait for a table. Most detail concerns *Sing* (2016), Buster Moon’s singing contest, its contestants, soundtrack, and
</item 10>

<item 11>
The Partridge Family
It ran from September 25 , 1970 , until March 23 , 1974 , on the ABC network as part of a Friday - night lineup , and had subsequent runs in syndication . The
family was loosely based on the real - life musical family The Cowsills , a popular band in the late 1960s and early 1970s . Contents ( hide ) 1 Premise 2
History 3 Cast and characters 3.1 Notable guest stars 4 Episodes 5 Production 5.1 Music 6 Broadcast history 6.1 Ratings 6.2 Syndication 7 Reception 7.1 Awards
and nominations 8 Media 8.1 Discography 8.2 Danny Bonaduce album 8.3 Animated spin - off 8.4 Board game 8.5 Comic books 8.6 Reunion special 8.7 Reunion on Danny
! 8.8 The New Partridge Family 8.9 DVD releases 9 See also 10 Notes 11 References 12 External links Premise ( edit ) The Partridge Family , season 1 .
</item 11>

<item 12>
The Partridge Family
More than one song was used as the theme song . Season 1 episodes feature the song `` When We 're Singin ' '' , which was replaced in subsequent seasons with ``
C'mon Get Happy '' . `` Five of us , and Mom working all day , we knew we could help her if our music would pay , Danny got Reuben to sell our song , and it
really came together when Mom sang along ... '' ( from `` When We 're Singin ' '' ) Later , under Farrell 's direction , the new version had new lyrics sung to
the `` When We 're Singin ' '' tune . With the new chorus finalized , `` C'mon Get Happy '' showcased the new verse : `` We had a dream , we 'd go travelin '
together , We 'd spread a little lovin ' then we 'd keep movin ' on .
</item 12>

<item 13>
*The Partridge Family* used two theme songs. Season 1 featured “When We’re Singin’,” whose lyrics describe the family helping their mother by making music, with
Danny getting Reuben to sell their song. In later seasons, it was replaced by “C’mon Get Happy.” Under Farrell’s direction, the new song used the original tune
with revised lyrics, including a verse about traveling together and spreading love.
</item 13>

<item 14>
The Partridge Family
The Partridge Family - wikipedia The Partridge Family Jump to : navigation , search The Partridge Family Genre Musical sitcom Created by Bernard Slade Starring
Shirley Jones David Cassidy Danny Bonaduce Susan Dey Suzanne Crough Jeremy Gelbwaks Dave Madden Brian Forster Theme music composer Diane Hilderbrand Danny
Janssen Wes Farrell Opening theme `` When We 're Singin ' '' ( 1970 -- 71 ) `` C'mon , Get Happy '' ( 1971 -- 74 ) Composer ( s ) George Duning Benny Golson
Warren Barker Hugo Montenegro Shorty Rogers Country of origin United States Original language ( s ) English No. of seasons No. of episodes 96 ( list of episodes
) Production Executive producer ( s ) Bob Claver Producer ( s ) William Bickley Paul Junger Witt Dale McRaven Larry Rosen Mel Swope Cinematography Fred Jackman
, Jr .
</item 14>

<item 15>
In the pilot, widowed bank teller Shirley Partridge agrees to sing with her children in their San Pueblo, California garage. Ten-year-old Danny finds manager
Reuben Kincaid, who helps turn their recording into a Top 40 hit. Shirley then agrees to tour with the family in a brightly painted 1957 Chevrolet school bus;
their first live show is at Caesars Palace in Las Vegas. Episodes balance suburban family life with the band’s musical performances and road adventures.
</item 15>

<item 16>
*The Proud Family* soundtrack is a Walt Disney release featuring music from the animated series. The album blends original songs by the show’s characters with
popular tracks by artists including Alicia Keys, Jhené Aiko, India Arie, and Solange Knowles and Destiny’s Child, who perform the theme song, alongside classic
soul by Aretha Franklin and The O’Jays. It spans soul, hip-hop, and hip-hop soul, and was released April 20, 2004,
</item 16>

<item 17>
*The Partridge Family* was an American musical sitcom created by Bernard Slade, with 96 episodes across an unspecified number of seasons. It starred Shirley
Jones, David Cassidy, Danny Bonaduce, Susan Dey, Suzanne Crough, Jeremy Gelbwaks, Dave Madden, and Brian Forster. Its opening themes were “When We’re Singin’”
(1970–71) and “C’mon, Get Happy” (1971–74). Bob Claver was executive
</item 17>

<item 18>
The excerpts cover several unrelated topics: Charlotte radio hosts John Boy and Billy’s syndicated comedy show; pizza chains and John’s Incredible Pizza
Company, a 1997-founded buffet and entertainment business with themed dining rooms; the 1978 film *Harper Valley PTA*; and *The Partridge Family*, ABC’s 1970–74
musical sitcom, its cast, hit recordings, spin-off, awards, and releases. Other items discuss *The Proud Family* soundtrack, actor-singer
</item 18>

<item 19>
Sing (2016 American film)
Despite an interruption by Judith , Ash sings her original rock song `` Set It All Free . '' Mike returns to the show and sings Frank Sinatra 's `` My Way . ''
Meena finally overcomes her fears and sings Stevie Wonder 's `` Do n't You Worry ' bout a Thing , '' which literally brings down the house . The show becomes a
success and impresses Nana , who was in the audience . Nana buys the lot and the theater is rebuilt and reopened . Voice cast ( edit ) Matthew McConaughey ,
Reese Witherspoon , Scarlett Johansson , Tori Kelly , Taron Egerton , and Nick Kroll at the film 's premiere at the Toronto International Film Festival .
Matthew McConaughey as Buster Moon , an optimistic koala who plans to save his theater from closure by holding a singing competition . Reese Witherspoon as
Rosita , a pig who gave up her teenage music dreams to become a devoted wife to Norman , and mother to their 25 piglets . Seth MacFarlane as Mike , an arrogant
street musician mouse with a big Frank Sinatra-esque voice .
</item 19>

<item 20>
*Sing* (2016) received several award nominations, including an Annie Award for music, Golden Globe nominations for animated feature and original song (“Faith”),
and nominations from AARP, Nickelodeon’s Kids’ Choice Awards, and the Saturn Awards. At the 2016 Hollywood Music in Media Awards, music supervisor Jojo
Villanueva won in the film category. Universal and Illumination announced a sequel, *Sing 2*, then slated for release on December 25, 202
</item 20>
=== END ITEM id=b4ba546dbb6408ad ===

=== ITEM id=b66fd50bb42d53d5 ===
Gold sentences and facts:
Sentence 0: The Sahara ( Arabic : الصحراء الكبرى ‎ , aṣ - ṣaḥrāʼ al - kubrá , ' the Great Desert ' ) is the largest hot desert and the third largest desert in the world after Antarctica and the Arctic . Its area of 9,200,000 square kilometres ( 3,600,000 sq mi ) is comparable to the area of China or the United States . The name ' Sahara ' is derived from dialectal Arabic word for `` desert '' , ṣaḥra ( صحرا / ˈsʕaħra / ) .
  Fact 0.0: The Sahara is a desert.
  Fact 0.1: The Sahara's Arabic name is الصحراء الكبرى, transliterated aṣ-ṣaḥrāʼ al-kubrá, meaning 'the Great Desert'.
  Fact 0.2: The Sahara is the largest hot desert in the world.
  Fact 0.3: The Sahara is the third largest desert in the world, after Antarctica and the Arctic.
  Fact 0.4: The Sahara's area is 9,200,000 square kilometres (3,600,000 sq mi).
  Fact 0.5: The Sahara's area is comparable to the area of China.
  Fact 0.6: The Sahara's area is comparable to the area of the United States.
  Fact 0.7: The name 'Sahara' is derived from a dialectal Arabic word for 'desert'.
  Fact 0.8: The dialectal Arabic word is ṣaḥra (صحرا).

Retrieved items:
<item 1>
Sahara
Oases support some life forms in extremely arid deserts . An intense Saharan dust storm sent a massive dust plume northwestward over the Atlantic Ocean on 2
March 2003 Butte naturally sculpted by the wind The Sahara covers large parts of Algeria , Chad , Egypt , Libya , Mali , Mauritania , Niger , Western Sahara ,
Sudan and Tunisia . It covers 9 million square kilometres ( 3,500,000 sq mi ) , amounting to 31 % of Africa . If all areas with a mean annual precipitation of
less than 250 mm were included , the Sahara would be 11 million square kilometres ( 4,200,000 sq mi ) . It is one of three distinct physiographic provinces of
the African massive physiographic division . The Sahara is mainly rocky hamada ( stone plateaus ) , Ergs ( sand seas - large areas covered with sand dunes )
form only a minor part , but many of the sand dunes are over 180 metres ( 590 ft ) high .
</item 1>

<item 2>
Sahara
Wind or rare rainfall shape the desert features : sand dunes , dune fields , sand seas , stone plateaus , gravel plains ( reg ) , dry valleys ( wadi ) , dry
lakes ( oued ) , and salt flats ( shatt or chott ) . Unusual landforms include the Richat Structure in Mauritania . Several deeply dissected mountains , many
volcanic , rise from the desert , including the Aïr Mountains , Ahaggar Mountains , Saharan Atlas , Tibesti Mountains , Adrar des Iforas , and the Red Sea hills
. The highest peak in the Sahara is Emi Koussi , a shield volcano in the Tibesti range of northern Chad . The central Sahara is hyperarid , with sparse
vegetation . The northern and southern reaches of the desert , along with the highlands , have areas of sparse grassland and desert shrub , with trees and
taller shrubs in wadis , where moisture collects . In the central , hyperarid region , there are many subdivisions of the great desert : Tanezrouft , the Ténéré
, the Libyan Desert , the Eastern Desert , the Nubian Desert and others .
</item 2>

<item 3>
Sahara
Of the 9,000,000 square kilometres ( 3,500,000 sq mi ) of desert land in the Sahara , an area of about 2,800,000 square kilometres ( 1,100,000 sq mi ) ( about
31 % of the total area ) receives an annual average rainfall amount of 10 millimetres ( 0.4 in ) or less , while some 1,500,000 square kilometres ( 580,000 sq
mi ) ( about 17 % of the total area ) receives an average of 5 millimetres ( 0.2 in ) or less . The annual average rainfall is virtually zero over a wide area
of some 1,000,000 square kilometres ( 390,000 sq mi ) in the eastern Sahara comprising deserts of : Libya , Egypt and Sudan ( Tazirbu , Kufra , Dakhla , Kharga
, Farafra , Siwa , Asyut , Sohag , Luxor , Aswan , Abu Simbel , Wadi Halfa ) where the long - term mean approximates 0.5 millimetres ( 0.02 in ) per year .
</item 3>

<item 4>
Sahara
Contents ( hide ) 1 Geography 2 Climate 2.1 Temperature 2.2 Precipitation 2.3 Desertification and prehistoric climate 2.3. 1 Evidence for cycles 3 Ecoregions 4
Flora and fauna 5 History 5.1 Kiffians 5.2 Tenerians 5.3 Tashwinat Mummy 5.4 Nubians 5.5 Egyptians 5.6 Phoenicians 5.7 Greeks 5.8 Urban civilization 5.9 Berbers
5.10 Islamic expansion 5.11 Ottoman Turkish era 5.12 European colonialism 5.13 Breakup of the empires and afterwards 6 People and languages 7 See also 8
References 9 Bibliography 10 External links Geography A geographical map of Africa , showing the ecological break that defines the Saharan area . An oasis in
the Ahaggar Mountains . Oases support some life forms in extremely arid deserts .
</item 4>

<item 5>
Sahara
Indeed , the extreme aridity of the Sahara can not be only explained by the subtropical high pressure . The Atlas Mountains , found in Algeria , Morocco and
Tunisia also help to enhance the aridity of the northern part of the desert . These major mountain ranges act as a barrier causing a strong rain shadow effect
on the leeward side by dropping much of the humidity brought by atmospheric disturbances along the polar front which affects the surrounding Mediterranean
climates . The primary source of rain in the Sahara is the Intertropical Convergence Zone , a continuous belt of low - pressure systems near the equator which
bring the brief , short and irregular rainy season to the Sahel and southern Sahara . Rainfall in this giant desert has to overcome the physical and atmospheric
barriers that normally prevent the production of precipitation . The harsh climate of the Sahara is characterized by : extremely low , unreliable , highly
erratic rainfall ; extremely high sunshine duration values ; high temperatures year - round ; negligible rates of relative humidity ; a significant diurnal
temperature variation ; and extremely high levels of potential evaporation which are the highest recorded worldwide . Temperature The sky is usually clear above
the desert and the sunshine duration is extremely high everywhere in the Sahara .
</item 5>

<item 6>
Sahara
The desert comprises much of North Africa , excluding the fertile region on the Mediterranean Sea coast , the Atlas Mountains of the Maghreb , and the Nile
Valley in Egypt and Sudan . It stretches from the Red Sea in the east and the Mediterranean in the north to the Atlantic Ocean in the west , where the landscape
gradually changes from desert to coastal plains . To the south , it is bounded by the Sahel , a belt of semi-arid tropical savanna around the Niger River valley
and the Sudan Region of Sub-Saharan Africa . The Sahara can be divided into several regions including : the western Sahara , the central Ahaggar Mountains , the
Tibesti Mountains , the Aïr Mountains , the Ténéré desert , and the Libyan Desert . For several hundred thousand years , the Sahara has alternated between
desert and savanna grassland in a 41,000 year cycle caused by changes ( `` precession '' ) in the Earth 's axis as it rotates around the sun , which change the
location of the North African Monsoon . It is next expected to become green in about 15,000 years ( 17,000 AD ) .
</item 6>

<item 7>
Sahara
Stone arrowheads , knives and scrapers from the era are commonly found . Burial items included pottery , jewelry , farming and hunting equipment , and assorted
foods including dried meat and fruit . Burial in desert environments appears to enhance Egyptian preservation rites , and the dead were buried facing due west .
By 3400 BCE , the Sahara was as dry as it is today , due to reduced precipitation and higher temperatures resulting from a shift in the Earth 's orbit . As a
result of this aridification , it became a largely impenetrable barrier to humans , with the remaining settlements mainly being concentrated around the numerous
oases that dot the landscape . Little trade or commerce is known to have passed through the interior in subsequent periods , the only major exception being the
Nile Valley . The Nile , however , was impassable at several cataracts , making trade and contact by boat difficult . Phoenicians Further information : History
of Western Sahara The people of Phoenicia , who flourished from 1200 -- 800 BCE , created a confederation of kingdoms across the entire Sahara to Egypt .
</item 7>

<item 8>
Sahara
Lake Victoria only recently became the source of the White Nile and dried out almost completely around 15 kya . The sudden subsequent movement of the ITCZ
southwards with a Heinrich event ( a sudden cooling followed by a slower warming ) , linked to changes with the El Niño - Southern Oscillation cycle , led to a
rapid drying out of the Saharan and Arabian regions , which quickly became desert . This is linked to a marked decline in the scale of the Nile floods between
2700 and 2100 BC . Ecoregions The major topographic features of the Saharan region . The Sahara comprises several distinct ecoregions . With their variations in
temperature , rainfall , elevation , and soil , these regions harbor distinct communities of plants and animals . The Atlantic coastal desert is a narrow strip
along the Atlantic coast where fog generated offshore by the cool Canary Current provides sufficient moisture to sustain a variety of lichens , succulents , and
shrubs . It covers an area of 39,900 square kilometers ( 15,400 sq mi ) in the south of Morocco and Mauritania .
</item 8>

<item 9>
Sahara
Sahara The Great Desert Desert A satellite image of the Sahara by NASA World Wind Countries Algeria , Chad , Egypt , Libya , Mali , Mauritania , Morocco , Niger
, Sudan , Tunisia Highest point Emi Koussi 3,415 m ( 11,204 ft ) - coordinates 19 ° 47 ′ 36 '' N 18 ° 33 ′ 6 '' E ﻿ / ﻿ 19.79333 ° N 18.55167 ° E ﻿ / 19.79333 ;
18.55167 Lowest point Qattara Depression − 133 m ( − 436 ft ) - coordinates 30 ° 0 ′ 0 '' N 27 ° 5 ′ 0 '' E ﻿ / ﻿ 30.00000 ° N 27.08333 ° E ﻿ / 30.00000 ;
27.08333 Length 4,800 km ( 2,983 mi ) , E / W Width 1,800 km ( 1,118 mi ) , N / S Area 9,200,000 km ( 3,552,140 sq mi ) Biome Desert This article contains
Arabic text .
</item 9>

<item 10>
Sahara
The southern limit of the Sahara is indicated botanically by the southern limit of Cornulaca monacantha ( a drought - tolerant member of the Chenopodiaceae ) ,
or northern limit of Cenchrus biflorus , a grass typical of the Sahel . According to climatic criteria , the southern limit of the Sahara corresponds to the 150
mm ( 5.9 in ) isohyet of annual precipitation ( this is a long - term average , since precipitation varies annually ) . Important cities located in the Sahara
include Nouakchott , the capital of Mauritania ; Tamanrasset , Ouargla , Béchar , Hassi Messaoud , Ghardaïa , and El Oued in Algeria ; Timbuktu in Mali ; Agadez
in Niger ; Ghat in Libya ; and Faya - Largeau in Chad . Climate The Sahara is the world 's largest low - latitude hot desert . The area is located in the horse
latitudes under the subtropical ridge , a significant belt of semi-permanent subtropical warm - core high pressure where the air from upper levels of the
troposphere tends to sink towards the ground .
</item 10>

<item 11>
Sahara
The southern fringe of the desert along the border with the Sahel receives summer cloudiness and rainfall due to the arrival of the Intertropical Convergence
Zone from the south and the annual average rainfall ranges from 100 millimetres ( 4 in ) to 250 millimetres ( 10 in ) . For example , Timbuktu , Mali and Agadez
, Niger are found in this zone . The vast central hyper - arid core of the desert is virtually never affected by northerly or southerly atmospheric disturbances
and permanently remains under the influence of the strongest anticyclonic weather regime , and the annual average rainfall can drop to less than 1 millimetre (
0.04 in ) . In fact , most of the Sahara receives less than 20 millimetres ( 0.8 in ) .
</item 11>

<item 12>
Sahara
Centralized states thus surrounded the desert on the north and east ; it remained outside the control of these states . Raids from the nomadic Berber people of
the desert were of constant concern to those living on the edge of the desert . Urban civilization Market on the main square of Ghardaïa ( 1971 ) An urban
civilization , the Garamantes , arose around 500 BCE in the heart of the Sahara , in a valley that is now called the Wadi al - Ajal in Fezzan , Libya . The
Garamantes achieved this development by digging tunnels far into the mountains flanking the valley to tap fossil water and bring it to their fields . The
Garamantes grew populous and strong , conquering their neighbors and capturing many slaves ( who were put to work extending the tunnels ) . The ancient Greeks
and the Romans knew of the Garamantes and regarded them as uncivilized nomads . However , they traded with them , and a Roman bath has been found in the
Garamantes ' capital of Garama . Archaeologists have found eight major towns and many other important settlements in the Garamantes ' territory .
</item 12>

<item 13>
Sahara
The Saharan halophytics cover 54,000 square kilometres ( 21,000 sq mi ) including : the Qattara and Siwa depressions in northern Egypt , the Tunisian salt lakes
of central Tunisia , Chott Melghir in Algeria , and smaller areas of Algeria , Mauritania , and the southern part of Morocco . The Tanezrouft is one of the
harshest regions on Earth as well as one of the hottest and driest parts of the Sahara , with no vegetation and very little life . It is along the borders of
Algeria , Niger ) ) and Mali , west of the Hoggar mountains . Flora and fauna The flora of the Sahara is highly diversified based on the bio-geographical
characteristics of this vast desert . Floristically , the Sahara has three zones based on the amount of rainfall received -- the Northern ( Mediterranean ) ,
Central and Southern Zones . There are two transitional zones -- the Mediterranean - Sahara transition and the Sahel transition zone . The Saharan flora
comprises around 2800 species of vascular plants . Approximately a quarter of these are endemic . About half of these species are common to the flora of the
Arabian deserts .
</item 13>

<item 14>
Sahara
Without proper rendering support , you may see question marks , boxes , or other symbols . Play media This video over the Sahara and the Middle East was taken
by the crew of Expedition 29 on board the International Space Station . Tadrart Acacus desert in western Libya , part of the Sahara . The top image shows the
Safsaf Oasis on the surface of the Sahara . The bottom ( using radar ) is the rock layer underneath , revealing black channels cut by the meandering of an
ancient river that once fed the oasis . The Sahara ( Arabic : الصحراء الكبرى ‎ , aṣ - ṣaḥrāʼ al - kubrá , ' the Great Desert ' ) is the largest hot desert and
the third largest desert in the world after Antarctica and the Arctic . Its area of 9,200,000 square kilometres ( 3,600,000 sq mi ) is comparable to the area of
China or the United States . The name ' Sahara ' is derived from dialectal Arabic word for `` desert '' , ṣaḥra ( صحرا / ˈsʕaħra / ) .
</item 14>

<item 15>
Sahara
It was long believed that the region had been this way since about 1600 BCE , after shifts in the Earth 's axis increased temperatures and decreased
precipitation , which led to the abrupt desertification of North Africa about 5,400 years ago . However , this theory has recently been called into dispute ,
when samples taken from several 7 million year old sand deposits led scientists to reconsider the timeline for desertification . Kiffians The Kiffian culture is
a prehistoric industry , or domain , that existed between 10,000 and 8,000 years ago in the Sahara , during the Neolithic Subpluvial . Human remains from this
culture were found in 2000 at a site known as Gobero , located in Niger in the Ténéré Desert . The site is known as the largest and earliest grave of Stone Age
people in the Sahara desert . The Kiffians were skilled hunters . Bones of many large savannah animals that were discovered in the same area suggest that they
lived on the shores of a lake that was present during the Holocene Wet Phase , a period when the Sahara was verdant and wet . The Kiffian people were tall ,
standing over six feet in height .
</item 15>

<item 16>
Sahara
The Garamantes ' civilization eventually collapsed after they had depleted available water in the aquifers and could no longer sustain the effort to extend the
tunnels further into the mountains . Berbers Zawiya at the entrance of Taghit , Algeria The Berber people occupied ( and still occupy ) much of the Sahara . The
Garamantes Berbers built a prosperous empire in the heart of the desert . The Tuareg nomads continue to inhabit and move across wide Sahara surfaces to the
present day . Islamic expansion Main articles : Trans - Saharan trade and Islamization of Sudan The Byzantine Empire ruled the northern shores of the Sahara
from the 5th to the 7th centuries . After the Muslim conquest of Arabia , specifically the Arabian peninsula , the Muslim conquest of North Africa began in the
mid-7th to early 8th centuries and Islamic influence expanded rapidly on the Sahara . By the end of 641 all of Egypt was in Muslim hands . Trade across the
desert intensified , and a significant slave trade crossed the desert . It has been estimated that from the 10th to 19th centuries some 6,000 to 7,000 slaves
were transported north each year .
</item 16>

<item 17>
Sahara
See also Arid Lands Information Network List of deserts List of deserts by area Neolithic Subpluvial Sahara Conservation Fund Sahara Sea Saharan explorers
References Jump up ^ `` Largest Desert in the World '' . Retrieved 30 December 2011 . Jump up ^ Cook , Kerry H. ; Vizy , Edward K. ( 2015 ) . `` Detection and
Analysis of an Amplified Warming of the Sahara Desert '' . Journal of Climate. 28 : 6560 . doi : 10.1175 / JCLI - D - 14 - 00230.1 . Jump up ^ `` Sahara . ''
Online Etymology Dictionary . Douglas Harper , Historian . Retrieved 25 June 2007 . Jump up ^ `` English - Arabic online dictionary '' . Online.ectaco.co.uk. 28
December 2006 . Retrieved 12 June 2010 . Jump up ^ Wehr , Hans ( 1994 ) . A Dictionary of Modern Written Arabic ( Arabic - English ) ( 4th ed . ) . Wiesbaden :
Otto Harrassowitz . p. 589 .
</item 17>

<item 18>
Sahara
Sahara Overland . Trailblazer Guides . Wade , Lizzie ( 2015 ) . Drones and Satellites Spot Lost Civilizations in Unlikely Places . Science ( American
Association for the Advancement of Science ) . DOI : 10.1126 / science. aaa7864 . External links Find more aboutSaharaat Wikipedia 's sister projects
Definitions from Wiktionary Media from Wikimedia Commons Travel guide from Wikivoyage About Sahara subsurface hydrology and planned usage of the aquifers World
deserts Desert Desertification List of deserts List of deserts by area Africa Algerian Bayuda Blue Chalbi Danakil Djurab Eastern Ferlo Farafra ( White )
Kalahari Libyan Moçâmedes Namib Nubian Nyiri Owami Richtersveld Sahara Tanezrouft Ténéré Western Asia Ad - Dahna Akshi Arabian Aral Karakum Aralkum Badain Jaran
Betpak - Dala Cholistan Dasht - e Kavir Dasht - e Khash Dasht - e Leili Dasht - e Loot Dasht - e Margo Dasht - e Naomid
</item 18>

<item 19>
Sahara
Rainfall is very unreliable and erratic in the Sahara as it may vary considerably year by year . In full contrast to the negligible annual rainfall amounts ,
the annual rates of potential evaporation are extraordinarily high , roughly ranging from 2,500 millimetres ( 100 in ) per year to more than 6,000 millimetres (
240 in ) per year in the whole desert . Nowhere else on Earth has air been found as dry and evaporative as in the Sahara region . However , at least two
instances of snowfall have been recorded in Sahara , in February 1979 and December 2016 , both in the town of Ain Sefra . Desertification and prehistoric
climate Main articles : Sahara pump theory , Green Sahara , Prehistoric North Africa , and North African climate cycles The climate of the Sahara has undergone
enormous variations between wet and dry over the last few hundred thousand years , believed to be caused by long - term changes in the North African climate
cycle that alters the path of the North African Monsoon - usually southward . The cycle is caused by a 41000 - year cycle in which the tilt of the earth changes
between 22 ° and 24.5 ° .
</item 19>

<item 20>
Sahara
These schemes often lead to soil degradation and salinization . Researchers from Hacettepe University ( Yücekutlu , N. et al. , 2011 ) have reported that
Saharan soil may have bio-available iron and also some essential macro and micro nutrient elements suitable for use as fertilizer for growing wheat . History
People lived on the edge of the desert thousands of years ago since the end of the last glacial period . The Sahara was then a much wetter place than it is
today . Over 30,000 petroglyphs of river animals such as crocodiles survive , with half found in the Tassili n'Ajjer in southeast Algeria . Fossils of dinosaurs
, including Afrovenator , Jobaria and Ouranosaurus , have also been found here . The modern Sahara , though , is not lush in vegetation , except in the Nile
Valley , at a few oases , and in the northern highlands , where Mediterranean plants such as the olive tree are found to grow .
</item 20>
=== END ITEM id=b66fd50bb42d53d5 ===
