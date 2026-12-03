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

This file has 2 items.

=== ITEM id=97b0e8aad4c586d6 ===
Gold sentences and facts:
Sentence 0: Microsoft Hyper - V, codenamed Viridian and formerly known as Windows Server Virtualization, is a native hypervisor; it can create virtual machines on x86 - 64 systems running Windows. Starting with Windows 8, Hyper - V superseded Windows Virtual PC as the hardware virtualization component of the client editions of Windows NT. A server computer running Hyper - V can be configured to expose individual virtual machines to one or more networks.
  Fact 0.0: Microsoft Hyper-V is codenamed Viridian.
  Fact 0.1: Microsoft Hyper-V was formerly known as Windows Server Virtualization.
  Fact 0.2: Microsoft Hyper-V is a native hypervisor.
  Fact 0.3: Microsoft Hyper-V can create virtual machines on x86-64 systems running Windows.
  Fact 0.4: Starting with Windows 8, Hyper-V superseded Windows Virtual PC.
  Fact 0.5: Hyper-V is the hardware virtualization component of the client editions of Windows NT.
  Fact 0.6: A server computer running Hyper-V can be configured to expose individual virtual machines to one or more networks.
Sentence 1: MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond, Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July 2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
  Fact 1.0: MSNBC is an American news cable and satellite television network.
  Fact 1.1: MSNBC provides news coverage and political commentary from NBC News on current events.
  Fact 1.2: MSNBC is owned by the NBCUniversal News Group.
  Fact 1.3: The NBCUniversal News Group is a unit of the NBCUniversal Television Group division of NBCUniversal.
  Fact 1.4: NBCUniversal is ultimately owned by Comcast.
  Fact 1.5: MSNBC and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit.
  Fact 1.6: The network's name comes from that 1996 partnership.
  Fact 1.7: msnbc.com and MSNBC had the same name.
  Fact 1.8: msnbc.com and MSNBC maintained separate corporate structures.
  Fact 1.9: msnbc.com and MSNBC maintained separate news operations.
  Fact 1.10: msnbc.com was headquartered on the Microsoft campus in Redmond, Washington.
  Fact 1.11: MSNBC operated out of NBC's headquarters in New York City.
  Fact 1.12: Microsoft divested its stakes in the MSNBC channel in 2005.
  Fact 1.13: Microsoft divested its stakes in msnbc.com in July 2012.
  Fact 1.14: The general news site was rebranded as NBCNews.com.
  Fact 1.15: A new msnbc.com was created as the online home of the cable channel.
Sentence 2: The Rachel Maddow Show (also abbreviated TRMS) is a daily news and opinion television program that airs on MSNBC, running in the 9:00 pm ET timeslot Monday through Friday. It is hosted by Rachel Maddow, who gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC. It is based on her former radio show of the same name. The show debuted on September 8, 2008.
  Fact 2.0: The Rachel Maddow Show is also abbreviated TRMS.
  Fact 2.1: The Rachel Maddow Show is a daily news and opinion television program.
  Fact 2.2: The Rachel Maddow Show airs on MSNBC.
  Fact 2.3: The Rachel Maddow Show runs in the 9:00 pm ET timeslot Monday through Friday.
  Fact 2.4: The Rachel Maddow Show is hosted by Rachel Maddow.
  Fact 2.5: Rachel Maddow gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC.
  Fact 2.6: The Rachel Maddow Show is based on Rachel Maddow's former radio show of the same name.
  Fact 2.7: The Rachel Maddow Show debuted on September 8, 2008.

Retrieved items:
<item 1>
Hyper-V
Microsoft Hyper - V, codenamed Viridian and formerly known as Windows Server Virtualization, is a native hypervisor; it can create virtual machines on x86 - 64
systems running Windows. Starting with Windows 8, Hyper - V superseded Windows Virtual PC as the hardware virtualization component of the client editions of
Windows NT. A server computer running Hyper - V can be configured to expose individual virtual machines to one or more networks.
</item 1>

<item 2>
High-definition television
The first regular broadcasts started on January 1, 2004 when the Belgian company Euro1080 launched the HD1 channel with the traditional Vienna New Year's
Concert. Test transmissions had been active since the IBC exhibition in September 2003, but the New Year's Day broadcast marked the official launch of the HD1
channel, and the official start of direct-to-home HDTV in Europe.
</item 2>

<item 3>
Microsoft Dangerous Creatures
Microsoft Dangerous Creatures is a discontinued educational programme by Microsoft Home. It was designed for Windows 3.1 and first published in August 1994. It
was included in the "Microsoft Home bundle pack" along with 'Encarta', 'Works Multimedia', Money and 'Arcade & Best of Windows Entertainment Pack'.
</item 3>

<item 4>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 4>

<item 5>
Nokia Lumia 530
The Nokia Lumia 530 is an entry-level smartphone developed by Microsoft Mobile that runs the Windows Phone 8.1 operating system.
</item 5>

<item 6>
Windows 98
The release of Windows 98 was preceded by a notable press demonstration at COMDEX in April 1998. Microsoft CEO Bill Gates was highlighting the operating
system's ease of use and enhanced support for Plug and Play (PnP). However, when presentation assistant Chris Capossela hot plugged a USB scanner in, the
operating system crashed, displaying a Blue Screen of Death. Bill Gates remarked after derisive applause and cheering from the audience, "That must be why we're
not shipping Windows 98 yet." Video footage of this event became a popular Internet phenomenon.
</item 6>

<item 7>
Windows Server 2012
Specification Windows Server 2012 Windows Server 2008 R2 Physical processors 64 64 Logical processors when Hyper - V is disabled 640 256 Logical processors when
Hyper - V is enabled 320 64 Memory 4 TB 2 TB Failover cluster nodes (in any single cluster) 64 16
</item 7>

<item 8>
The Rachel Maddow Show
The Rachel Maddow Show (also abbreviated TRMS) is a daily news and opinion television program that airs on MSNBC, running in the 9:00 pm ET timeslot Monday
through Friday. It is hosted by Rachel Maddow, who gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC. It
is based on her former radio show of the same name. The show debuted on September 8, 2008.
</item 8>

<item 9>
Veoh
Veoh is an Internet television company based in San Diego, California. It allows users to find and watch major studio content, independent productions and
user-generated material. The company is a subsidiary of Israeli start-up Qlipso.
</item 9>

<item 10>
VT100
The VT100 is a video terminal, introduced in August 1978 by Digital Equipment Corporation (DEC). It was one of the first terminals to support ANSI escape codes
for cursor control and other tasks, and added a number of extended codes for special features like controlling the status lights on the keyboard. This led to
rapid uptake of the ANSI standard, becoming the de facto standard for terminal emulators.
</item 10>

<item 11>
Marketwired
Marketwired is a press release distribution service headquartered in Toronto, Ontario, Canada. Marketwired was founded in 1993 and incorporated in the U.S. in
1999. The company distributes press releases via traditional methods (Associated Press, Bloomberg, etc.) as well as new media methods and other services.
</item 11>

<item 12>
USB
The original USB 1.0 specification, which was introduced in January 1996, defined data transfer rates of 1.5 Mbit/s "Low Speed" and 12 Mbit/s "Full Speed".
Microsoft Windows 95, OSR 2.1 provided OEM support for the devices. The first widely used version of USB was 1.1, which was released in September 1998. The 12
Mbit/s data rate was intended for higher-speed devices such as disk drives, and the lower 1.5 Mbit/s rate for low data rate devices such as joysticks. Apple
Inc.'s iMac was the first mainstream product with USB and the iMac's success popularized USB itself. Following Apple's design decision to remove all legacy
ports from the iMac, many PC manufacturers began building legacy-free PCs, which led to the broader PC market using USB as a standard.
</item 12>

<item 13>
Mishael Morgan
Marie - Charms Mishael Morgan (born July 15, 1986) known professionally as Mishael Morgan, is a Trinidadian - Canadian actress known for the role of Hilary
Curtis on CBS Daytime soap opera, The Young and the Restless.
</item 13>

<item 14>
Database
As computers grew in speed and capability, a number of general-purpose database systems emerged; by the mid-1960s a number of such systems had come into
commercial use. Interest in a standard began to grow, and Charles Bachman, author of one such product, the Integrated Data Store (IDS), founded the "Database
Task Group" within CODASYL, the group responsible for the creation and standardization of COBOL. In 1971 the Database Task Group delivered their standard, which
generally became known as the "CODASYL approach", and soon a number of commercial products based on this approach entered the market.
</item 14>

<item 15>
Dell
Dell service and support brands include the Dell Solution Station (extended domestic support services, previously "Dell on Call"), Dell Support Center (extended
support services abroad), Dell Business Support (a commercial service-contract that provides an industry-certified technician with a lower call-volume than in
normal queues), Dell Everdream Desktop Management ("Software as a Service" remote-desktop management, originally a SaaS company founded by Elon Musk's cousin,
Lyndon Rive, which Dell bought in 2007), and Your Tech Team (a support-queue available to home users who purchased their systems either through Dell's website
or through Dell phone-centers).
</item 15>

<item 16>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017
- 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
</item 16>

<item 17>
IOS version history
1 15G77 64 - bit ARM Jul 9, 2018 N / A 12.0 Public beta 5 16A5345f Aug 7, 2018 Legend: Discontinued Current Beta
</item 17>

<item 18>
IPod
Apple did not develop the iPod software entirely in-house, instead using PortalPlayer's reference platform based on two ARM cores. The platform had rudimentary
software running on a commercial microkernel embedded operating system. PortalPlayer had previously been working on an IBM-branded MP3 player with Bluetooth
headphones. Apple contracted another company, Pixo, to help design and implement the user interface under the direct supervision of Steve Jobs. As development
progressed, Apple continued to refine the software's look and feel. Starting with the iPod Mini, the Chicago font was replaced with Espy Sans. Later iPods
switched fonts again to Podium Sans—a font similar to Apple's corporate font, Myriad. iPods with color displays then adopted some Mac OS X themes like Aqua
progress bars, and brushed metal meant to evoke a combination lock. In 2007, Apple modified the iPod interface again with the introduction of the
sixth-generation iPod Classic and third-generation iPod Nano by changing the font to Helvetica and, in most cases, splitting the screen in half by displaying
the menus on the left and album artwork, photos, or videos on the right (whichever was appropriate for the selected item).
</item 18>

<item 19>
Microsoft Windows version history
Microsoft Windows was announced by Bill Gates on November 10, 1983. Microsoft introduced Windows as a graphical user interface for MS - DOS, which had been
introduced a couple of years earlier. In the 1990s, the product line evolved from an operating environment into a fully complete, modern operating system over
two lines of development, each with their own separate codebase.
</item 19>

<item 20>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 20>

<item 21>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 21>

<item 22>
Real Time with Bill Maher
Real Time with Bill Maher is a talk show that airs weekly on HBO, hosted by comedian and political satirist Bill Maher. Much like his previous series
"Politically Incorrect" on Comedy Central and later ABC, "Real Time" features a panel of guests who discuss current events in politics and the media. Unlike the
previous show, guests are usually better versed in the subject matter: more experts such as journalists, professors, and politicians participate in the panel,
and fewer actors and celebrities are included.
</item 22>

<item 23>
MSNBC
MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is
owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC
and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the
same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond,
Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July
2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
</item 23>

<item 24>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 24>

<item 25>
WUSH
WUSH is a country music formatted broadcast radio station licensed to Poquoson, Virginia, serving Hampton Roads. WUSH is owned and operated by Sinclair
Telecable, Inc.
</item 25>

<item 26>
WFMK
WFMK (99.1 FM) is an adult contemporary radio station licensed to East Lansing, Michigan and serving the Lansing radio market. The station is owned by
Townsquare Media and broadcasts in HD radio.
</item 26>

<item 27>
Roshni Nadar
Roshni Nadar grew up in Delhi, studied in Vasant Valley School and graduated from Northwestern University majoring in Communication with a focus on
Radio/TV/Film. She also graduated with a Masters in Business Administration having a focus on Social Enterprise Management and Strategy from the Kellogg School
of Management. She worked in various companies as a producer before joining HCL. Within a year of her joining HCL, she was elevated as executive director and
CEO of HCL Corporation.
</item 27>

<item 28>
X Window System
The X Window System (X11, or simply X) is a windowing system for bitmap displays, common on Unix-like operating systems.
</item 28>

<item 29>
Richard Stallman
In 1985, Stallman published the GNU Manifesto, which outlined his motivation for creating a free operating system called GNU, which would be compatible with
Unix. The name GNU is a recursive acronym for "GNU's Not Unix". Soon after, he started a nonprofit corporation called the Free Software Foundation to employ
free software programmers and provide a legal infrastructure for the free software movement. Stallman is the nonsalaried president of the FSF, which is a
501(c)(3) nonprofit organization founded in Massachusetts. Stallman popularized the concept of copyleft, a legal mechanism to protect the modification and
redistribution rights for free software. It was first implemented in the GNU Emacs General Public License, and in 1989 the first program-independent GNU General
Public License (GPL) was released. By then, much of the GNU system had been completed.
</item 29>

<item 30>
Pirates of Silicon Valley
Pirates of Silicon Valley is an original 1999 American made for television biographical drama film, directed by Martyn Burke and starring Noah Wyle as Steve
Jobs and Anthony Michael Hall as Bill Gates. Spanning the years 1971–1997 and based on Paul Freiberger and Michael Swaine's 1984 book "Fire in the Valley: The
Making of the Personal Computer, "it explores the impact of the rivalry between Jobs (Apple Computer) and Gates (Microsoft) on the development of the personal
computer.
</item 30>

<item 31>
Xbox 360
Noire. In addition, Xbox 360 versions of cross-platform games were generally considered superior to their PS3 counterparts in 2006 and 2007, due in part to the
difficulties of programming for the PS3.
</item 31>

<item 32>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 32>

<item 33>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 33>

<item 34>
Jim Halpert
His character serves as the intelligent, mild - mannered straight man role to Michael, although it is also defined by a rivalrous pranking on fellow salesman
Dwight Schrute and a romantic interest in receptionist Pam Beesly, whom he begins dating in the fourth season, marries in the sixth, and has children with in
the sixth and eighth.
</item 34>

<item 35>
Windows 8
Internet Explorer 10 is included as both a desktop program and a touch-optimized app, and includes increased support for HTML5, CSS3, and hardware acceleration.
The Internet Explorer app does not support plugins or ActiveX components, but includes a version of Adobe Flash Player that is optimized for touch and low power
usage. Initially, Adobe Flash would only work on sites included on a "Compatibility View" whitelist; however, after feedback from users and additional
compatibility tests, an update in March 2013 changed this behavior to use a smaller blacklist of sites with known compatibility issues instead, allowing Flash
to be used on most sites by default. The desktop version does not contain these limitations.
</item 35>

<item 36>
Mary Ann Love
Mary Ann Love (born February 21, 1940) is an American politician from Maryland and a member of the Democratic Party. She served 4 full terms in the Maryland
House of Delegates, representing Maryland's District 32. Love was originally appointed to the seat in 1993, but has since been elected in her own right. She
most recently served on the Economic Matters Committee. Love declined to run for reelection in 2014.
</item 36>

<item 37>
Windows 10 Mobile
Windows 10 Mobile is a mobile operating system developed by Microsoft. First released in 2015, it is a successor to Windows Phone 8.1, but was marketed by
Microsoft as being an edition of its PC operating system Windows 10.
</item 37>

<item 38>
Moross House
The Moross House is a house located at 1460 East Jefferson Avenue in Detroit, Michigan. It is one of the oldest surviving brick house in the city; it was
designated a Michigan State Historic Site in 1971 and listed on the National Register of Historic Places in 1972.
</item 38>

<item 39>
Psyb0t
Psyb0t or Network Bluepill is a computer worm discovered in January 2009. It is thought to be unique in that it can infect routers and high-speed modems.
</item 39>

<item 40>
Xbox One system software
The Xbox One system software, sometimes called the Xbox OS, is the operating system for the eighth-generation home video game console, Xbox One. It is a
Microsoft Windows-based operating system using the Hyper-V virtual machine monitor and contains separate operating systems for games and applications that can
run on the console. It is located on the internal HDD for day-to-day usage, while also being duplicated on the internal NAND storage of the console for recovery
purposes and factory reset functionality.
</item 40>

<item 41>
WMHG
WMHG (1600 AM, "Unforgettable Magic") was a radio station in Muskegon, Michigan. It broadcast a MOR/Oldies format. WMHG used ABC Radio Networks'
satellite-delivered "Timeless Favorites" (formerly known as "Stardust") format.
</item 41>

<item 42>
Windows 8
The three desktop editions of Windows 8 support 32-bit and 64-bit architectures; retail copies of Windows 8 include install DVDs for both architectures, while
the online installer automatically installs the version corresponding with the architecture of the system's existing Windows installation. The 32-bit version
runs on CPUs compatible with x86 architecture 3rd generation (known as IA-32) or newer, and can run 32-bit and 16-bit applications, although 16-bit support must
be enabled first. (16-bit applications are developed for CPUs compatible with x86 2nd generation, first conceived in 1978. Microsoft started moving away from
this architecture after Windows 95.)
</item 42>

<item 43>
Olympic Channel (American TV channel)
Olympic Channel Launched July 15, 2017 (2017 - 07 - 15) (as the Olympic Channel) Owned by NBC Olympics United States Olympic Committee NBC Sports Group
(NBCUniversal) Picture format 1080i HDTV Slogan Home of Team USA Country United States Language English Broadcast area Nationwide Headquarters New York City,
New York Colorado Springs, Colorado Formerly called Bravo HD+ (2003 -- 2004) Universal HD (2004 -- 2017) Sister channel (s) NBCSN Golf Channel NBC Sports
Regional Networks Website Official website Availability Satellite DirecTV Channel 624 Dish Network Channel 389 Cable Xfinity Channel 1419 Altice USA Channel 225
Available on some cable systems Channel slots vary on each provider IPTV AT&T U-verse Channel 667 (SD) Channel 1667 (HD) Verizon FIOS Channel 91 (SD) Channel
591 (HD) Streaming media Hulu PlayStation Vue Sling TV DirecTV Now YouTube TV Fubo TV Internet Protocol television
</item 43>

<item 44>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 44>

<item 45>
Matilde Zimmermann
Matilde Zimmermann (born September 6, 1943) is an American author and professor who ran as the Socialist Workers Party candidate for United States Vice
President in 1980. The party had three different Presidential candidates that year, Andrew Pulley, Richard H. Congress and Clifton DeBerry depending on the
state. She was at the time a writer for the party newspaper "The Militant". Zimmermann also ran as an alternate vice presidential candidate for Andrea Gonzales
in some states in 1984; Melvin T. Mason was the presidential candidate.
</item 45>

<item 46>
Drift: The Unmooring of American Military Power
Drift: The Unmooring of American Military Power is a 2012 book by Rachel Maddow. Her first book, "Drift" explores the premise that the manner in which the
United States goes to war has gradually become more secretive and less democratic. In "Drift", Maddow examines how American declarations of war have
incrementally shifted from being congressionally approved to being centralized in the hands of the American president. The book's scope spans from the Vietnam
War to the wars in Iraq and Afghanistan.
</item 46>

<item 47>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 47>

<item 48>
Real Time with Bill Maher
2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 -
01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18)
November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November
20,
</item 48>

<item 49>
Madonna (entertainer)
To allow for greater movement while dancing and singing, Madonna was one of the earliest adopters of hands-free radio-frequency headset microphones, with the
headset fastened over the ears or the top of the head, and the microphone capsule on a boom arm that extended to the mouth. Because of her prominent usage, the
microphone design came to be known as the "Madonna mic". Metz noted that Madonna represents a paradox as she is often perceived as living her whole life as a
performance. While her big-screen performances are panned, her live performances are critical successes. Madonna was the first artist to have her concert tours
as reenactment of her music videos. Author Elin Diamond explained that reciprocally, the fact that images from Madonna's videos can be recreated in a live
setting enhances the realism of the original videos. Thus her live performances have become the means by which mediatized representations are naturalized.
Taraborrelli said that encompassing multimedia, latest technology and sound systems, Madonna's concerts and live performances are deemed as "extravagant show
piece, a walking art show."
</item 49>

<item 50>
I/O Controller Hub
I/O Controller Hub (ICH) is a family of Intel southbridge microchips used to manage data communications between a CPU and a motherboard, specifically Intel
chipsets based on the Intel Hub Architecture. It is designed to be paired with a second support chip known as a northbridge. As with any other southbridge, the
ICH is used to connect and control peripheral devices.
</item 50>

<item 51>
Business @ the Speed of Thought
Business @ the Speed of Thought is a book written by Bill Gates and Collins Hemingway in 1999. It discusses how business and technology are integrated, and
explains how digital infrastructures and information networks can help someone get an edge on the competition.
</item 51>

<item 52>
Electronic Super Joy
Electronic Super Joy is a platform video game created by Michael Todd. The game is available for Microsoft Windows, OS X, Linux, Nintendo Wii U, PlayStation 4
and Xbox One. A PlayStation Vita release was planned, but later cancelled. The developers have announced plans to publish it on iOS and Android.
</item 52>

<item 53>
CP/M-86
CP/M-86 was a version of the CP/M operating system that Digital Research (DR) made for the Intel 8086 and Intel 8088. The system commands are the same as in
CP/M-80. Executable files used the relocatable .CMD file format. Digital Research also produced a multi-user multitasking operating system compatible with
CP/M-86, MP/M-86, which later evolved into Concurrent CP/M-86. When an emulator was added to provide PC DOS compatibility, the system was renamed Concurrent
DOS, which later became Multiuser DOS, of which REAL/32 is the latest incarnation. The DOS Plus, FlexOS, and DR DOS families of operating systems started as
derivations of Concurrent DOS as well.
</item 53>

<item 54>
Politically Incorrect
Politically Incorrect was an American late-night, half-hour political talk show hosted by Bill Maher that aired from 1993 to 2002. It premiered on Comedy
Central in 1993, moved to ABC in January 1997, and was canceled in 2002.
</item 54>

<item 55>
Windows Vista
Windows Vista is an operating system that was produced by Microsoft for use on personal computers, including home and business desktops, laptops, tablet PCs and
media center PCs. Development was completed on November 8, 2006, and over the following three months, it was released in stages to computer hardware and
software manufacturers, business customers and retail channels. On January 30, 2007, it was released worldwide and was made available for purchase and download
from the Windows Marketplace; it is the first release of Windows to be made available through a digital distribution platform. The release of Windows Vista came
more than five years after the introduction of its predecessor, Windows XP, the longest time span between successive releases of Microsoft Windows desktop
operating systems.
</item 55>

<item 56>
Hypertext Transfer Protocol
Development of HTTP was initiated by Tim Berners-Lee at CERN in 1989. Development of HTTP standards was coordinated by the Internet Engineering Task Force
(IETF) and the World Wide Web Consortium (W3C), culminating in the publication of a series of Requests for Comments (RFCs). The first definition of HTTP/1.1,
the version of HTTP still in common use, occurred in RFC 2068 in 1997, although this was made obsolete by RFC 2616 in 1999 and then again by the RFC 7230 family
of RFCs in 2014.
</item 56>

<item 57>
Microcomputer
In 1979, the launch of the VisiCalc spreadsheet (initially for the Apple II) first turned the microcomputer from a hobby for computer enthusiasts into a
business tool. After the 1981 release by IBM of its IBM PC, the term personal computer became generally used for microcomputers compatible with the IBM PC
architecture (PC compatible).
</item 57>

<item 58>
List of longest-running United States television series
Length Number of seasons Series Network First broadcast Last broadcast Number of episodes Notes 70 years 69 Meet the Press (NBC News) NBC November 6, 1947
present 3,600 + (weekly) Longest - running show. 70 years 68 CBS Evening News (CBS News) CBS May 3, 1948 present 16,400 + Longest - running network newscast. 69
years 67 Music & the Spoken Word Syndicated October 1949 present 4,500 + Longest - running non-news television program. 66 years 65 Hallmark Hall of Fame NBC
December 24, 1951 * December 17, 1978 243 + Not broadcast on a regular schedule, with only a limited number of productions per year.
</item 58>

<item 59>
Windows Server 2012
Unlike its predecessor, Windows Server 2012 has no support for Itanium - based computers, and has four editions. Various features were added or improved over
Windows Server 2008 R2 (with many placing an emphasis on cloud computing), such as an updated version of Hyper - V, an IP address management role, a new version
of Windows Task Manager, and ReFS, a new file system. Windows Server 2012 received generally good reviews in spite of having included the same controversial
Metro - based user interface seen in Windows 8.
</item 59>

<item 60>
Videotelephony
In May 2005, the first high definition video conferencing systems, produced by LifeSize Communications, were displayed at the Interop trade show in Las Vegas,
Nevada, able to provide video at 30 frames per second with a 1280 by 720 display resolution. Polycom introduced its first high definition video conferencing
system to the market in 2006. As of the 2010s, high definition resolution for videoconferencing became a popular feature, with most major suppliers in the
videoconferencing market offering it.
</item 60>

<item 61>
James W. Clise House
The James W. Clise House is a house located within Marymoor Park in Redmond, Washington, United States, listed on the National Register of Historic Places.
</item 61>

<item 62>
HOSA (organization)
HOSA - Future Health Professionals, formerly known as Health Occupations Students of America (HOSA), is a national career and technical student organization
endorsed by the U.S. Department of Education and the Health Science Technology Education Division of ACTE. HOSA is composed of middle school, secondary, and
post secondary / collegiate students, along with professional, alumni, and honorary members. It is headquartered in Southlake, Texas, and is the largest student
organization which prepares students to enter the healthcare field.
</item 62>

<item 63>
Process Explorer
Process Explorer is a freeware task manager and system monitor for Microsoft Windows created by SysInternals, which has been acquired by Microsoft and
re-branded as Windows Sysinternals. It provides the functionality of Windows Task Manager along with a rich set of features for collecting information about
processes running on the user's system. It can be used as the first step in debugging software or system problems.
</item 63>

<item 64>
IOS version history
2 11D257 32 / 64 - bit ARM 32 / 64 - bit ARM 32 / 64 - bit 000000002014 - 06 - 30 - 0000 Jun 30, 2014 N / A N / A 9.3. 5 13G36 000000002016 - 08 - 25 - 0000 Aug
25, 2016 2, 3, Mini 1 4S 5 10.3.
</item 64>

<item 65>
Hallmark Movies & Mysteries
Hallmark Movies & Mysteries Launched January 20, 2004; 14 years ago (2004 - 01 - 20) Owned by Crown Media Holdings Picture format 1080i (HDTV) (HD feed
downgraded to letterboxed 480i for SDTVs) Country United States Language English Broadcast area Nationwide Headquarters Studio City, Los Angeles, California
Formerly called Hallmark Movie Channel (2004 -- 2014) Sister channel (s) Hallmark Channel Hallmark Drama Website Official website Availability Satellite DirecTV
565 (HD) Dish Network 187 (HD / SD) 9444 (HD) Cable Available on many cable systems check local listings IPTV Verizon FiOS 739 (HD) 239 (SD) AT&T U-verse 1366
(HD) 366 (SD) Sling TV Internet Protocol television PlayStation Vue Internet Protocol television
</item 65>

<item 66>
The Office (American TV series)
Jim and Pam marry and have a baby named Cecelia Marie Halpert. Meanwhile, Andy and Erin develop mutual interest in one another, but find their inherent
awkwardness inhibits his attempts to ask her out on a date. Rumors of bankruptcy begin to surround Dunder Mifflin, and by Christmas, Wallace announces to the
branch that Dunder Mifflin has accepted a buyout from Sabre Corporation, a printer company. While Wallace and other executives are let go, the Scranton office
survives due to its relative success within the company, and Michael Scott is now the highest level employee at Dunder Mifflin.  In the season finale, Dwight
buys the office park. Michael agrees to make an announcement to the press regarding a case of faulty printers. When Jo Bennet, Sabre CEO, asks how she can repay
him, Michael responds that she could bring Holly back to the Scranton branch.
</item 66>

<item 67>
Meet the Press
The program has been hosted by 12 different moderators to date, beginning with creator Martha Rountree. The show's moderator since 2014 is Chuck Todd, who also
serves as political director for NBC News.
</item 67>

<item 68>
Windows Server 2016
Windows Server 2016 is a server operating system developed by Microsoft as part of the Windows NT family of operating systems, developed concurrently with
Windows 10. The first early preview version (Technical Preview) became available on 1 October 2014 together with the first technical preview of System Center.
Windows Server 2016 was released on 26 September 2016 at Microsoft's Ignite conference and became generally available on 12 October 2016.
</item 68>

<item 69>
Mary E. Switzer
Mary Elizabeth Switzer (February 16, 1900 - October 16, 1971) was an American public administrator and social reformer. She is best remembered for her work on
the 1954 Vocational Rehabilitation Act, which provided a great expansion of vocational rehabilitation service for people with disabilities. She publicized the
government's growing role in vocational rehabilitation and encouraged expansion of vocational rehabilitation projects among non-governmental organizations.
</item 69>

<item 70>
Unix shell
Almquist shell (ash): written as a BSD - licensed replacement for the Bourne Shell; often used in resource - constrained environments. The sh of FreeBSD, NetBSD
(and their derivatives) are based on ash that has been enhanced to be POSIX conformant for the occasion. Bourne - Again shell (bash): written as part of the GNU
Project to provide a superset of Bourne Shell functionality. This shell can be found installed and is the default interactive shell for users on most Linux and
macOS systems. Debian Almquist shell (dash): a modern replacement for ash in Debian and Ubuntu Korn shell (ksh): written by David Korn based on the Bourne shell
sources while working at Bell Labs Public domain Korn shell (pdksh) MirBSD Korn shell (mksh): a descendant of the OpenBSD / bin / ksh and pdksh, developed as
part of MirOS BSD Z shell (zsh): a relatively modern shell that is backward compatible with bash Busybox: a set of Unix utilities for small and embedded
systems, which includes 2 shells: ash, a derivative of the Almquist shell; and hush, an independent implementation of a Bourne shell.
</item 70>

<item 71>
Martha Stewart
On October 19, 1999, Martha Stewart Living Omnimedia went public on the New York Stock Exchange under the ticker symbol MSO. The initial public offering was set
at $18 per share, and rallied to $38 by the end of trading, making Stewart a billionaire on paper and the first female, self-made billionaire in the U.S. The
stock price slowly went down to $16 per share by February 2002. Stewart was then and continues to be the majority shareholder, commanding 96% control of voting
power in the company.
</item 71>

<item 72>
Too Human
Too Human is an action role-playing game developed by Canadian developer Silicon Knights and published by Microsoft Studios for the Xbox 360 in August 2008. The
game is notable for having remained in development hell for almost ten years, originally planned for release on the Sony PlayStation in 1999. Development later
went into the Nintendo GameCube in 2000, before eventually selling the rights to Microsoft in 2005 and becoming an Xbox 360 exclusive.
</item 72>

<item 73>
Itanium
In 1989, HP determined that Reduced Instruction Set Computing (RISC) architectures were approaching a processing limit at one instruction per cycle. HP
researchers investigated a new architecture, later named Explicitly Parallel Instruction Computing (EPIC), that allows the processor to execute multiple
instructions in each clock cycle. EPIC implements a form of very long instruction word (VLIW) architecture, in which a single instruction word contains multiple
instructions. With EPIC, the compiler determines in advance which instructions can be executed at the same time, so the microprocessor simply executes the
instructions and does not need elaborate mechanisms to determine which instructions to execute in parallel.
</item 73>

<item 74>
This Divided State
This Divided State is a documentary film by first-time filmmaker Steven Greenstreet that details the conflict that erupted at Utah Valley State College, now
called Utah Valley University, when controversial figure Michael Moore was scheduled to come speak on campus shortly before the 2004 presidential election.
</item 74>

<item 75>
Rochester Community Schools (Michigan)
Rochester Community Schools District serves Rochester, the majority of both Oakland Township, and Rochester Hills, as well as parts of Orion Township and Auburn
Hills in northeast Oakland County and parts of Shelby Township and Washington Township in northwest Macomb County, in the U.S. state of Michigan. It currently
has upwards of 14,500 students in 21 buildings, all located in Rochester Hills and Oakland Township, Michigan. The Administration Center is located in the city
of Rochester.
</item 75>

<item 76>
Windows NT
Windows NT is a family of operating systems produced by Microsoft, the first version of which was released on July 27, 1993. It is a processor-independent,
multiprocessing and multi-user operating system.
</item 76>

<item 77>
System X (computing)
System X (pronounced ""System Ten"") was a supercomputer assembled by Virginia Tech's Advanced Research Computing facility in the summer of 2003. Costing US$5.2
million, it was originally composed of 1,100 Apple Power Mac G5 computers with dual 2.0 GHz processors. System X was decommissioned on May 21, 2012.
</item 77>

<item 78>
Webex
Subrah Iyar, and Min Zhu founded WebEx in 1995. Neel Kamal co-created the video conference call software under the name VideoTouch, which was later renamed to
WebEx. (The WebEx name was origninally trademarked by Mark Eppley of Traveling Software for an offline browser software product originally developed and named
by a company called "Milktruck". Zhu had co-founded Future Labs (one of the first companies to produce multi-point document-collaboration software) in 1991. Zhu
met Iyar, then a vice-president and general manager of Quarterdeck, when Quarterdeck acquired Future Labs in 1996. Iyar became president of Future Labs, which
had become a Quarterdeck subsidiary, and the same year Iyar and Zhu went on to co-found WebEx. On March 15, 2007, Cisco Systems announced it would acquire WebEx
for $3.2 billion.
</item 78>

<item 79>
Windows XP
Windows XP is a personal computer operating system produced by Microsoft as part of the Windows NT family of operating systems. It was released to manufacturing
on August 24, 2001, and broadly released for retail sale on October 25, 2001.
</item 79>

<item 80>
USB flash drive
USB flash drives use the USB mass storage device class standard, supported natively by modern operating systems such as Windows, Linux, macOS and other Unix -
like systems, as well as many BIOS boot ROMs. USB drives with USB 2.0 support can store more data and transfer faster than much larger optical disc drives like
CD - RW or DVD - RW drives and can be read by many other systems such as the Xbox 360, PlayStation 3, DVD players, automobile entertainment systems, and in a
number of handheld devices such as smartphones and tablet computers, though the electronically similar SD card is better suited for those devices.
</item 80>

<item 81>
Heather Morgan
Heather Morgan is an American actress and comedian. She was a cast member and writer on "The Dana Carvey Show", writing and performing such notable skits as
Jenny and First Ladies as Dogs, the latter being called "one of the two or three funniest things on the show" by writer and producer Robert Smigel. Morgan
wrote, produced and starred in the movie "Bark!" which was nominated for a Grand Jury Prize at the 2002 Sundance Film Festival. She is an alum of The
Groundlings.
</item 81>

<item 82>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 82>

<item 83>
IOS version history
3 14G60 000000002017 - 07 - 19 - 0000 Jul 19, 2017 5, 5C N / A 11.3 15E216 / 15E218 64 - bit ARM 64 - bit ARM 64 - bit 000000002018 - 03 - 29 - 0000 Mar 29,
2018 N / A N / A N / A 11.4 Beta 2 15F5049c 000000002018 - 04 - 16 - 0000 Apr 16, 2018 N / A N / A N / A Legend: Discontinued Current Beta
</item 83>

<item 84>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 84>

<item 85>
History of the web browser
Precursors to the web browser emerged in the form of hyperlinked applications during the mid and late 1980s, and following these, Tim Berners - Lee is credited
with developing in 1990 both the first web server, and the first web browser, called WorldWideWeb (no spaces) and later renamed Nexus. Many others were soon
developed, with Marc Andreessen's 1993 Mosaic (later Netscape), being particularly easy to use and install, and often credited with sparking the internet boom
of the 1990s. Today, the major web browsers are Chrome, Safari, Internet Explorer, Firefox, and Edge.
</item 85>

<item 86>
Daylight saving time
Microsoft Windows keeps the system real-time clock in local time. This causes several problems, including compatibility when multi booting with operating
systems that set the clock to UTC, and double-adjusting the clock when multi booting different Windows versions, such as with a rescue boot disk. This approach
is a problem even in Windows-only systems: there is no support for per-user timezone settings, only a single system-wide setting. In 2008 Microsoft hinted that
future versions of Windows will partially support a Windows registry entry RealTimeIsUniversal that had been introduced many years earlier, when Windows NT
supported RISC machines with UTC clocks, but had not been maintained. Since then at least two fixes related to this feature have been published by Microsoft.
</item 86>

<item 87>
Robert J. Bach
Robert J. Bach (born December 31, 1961), commonly known as Robbie Bach, was the President of Entertainment & Devices Division at Microsoft. He led the division
that was responsible for the Xbox, Xbox 360, Zune, Games for Windows, Windows Phone and the Microsoft TV platform. After 22 years at Microsoft, Robbie announced
his retirement from Microsoft effective in the fall of 2010. Robbie now speaks to corporate, academic and civic groups across the country and in 2015 completed
his first book, Xbox Revisited: A Game Plan for Corporate and Civic Renewal.
</item 87>

<item 88>
USB
A group of seven companies began the development of USB in 1994: Compaq, DEC, IBM, Intel, Microsoft, NEC, and Nortel. The goal was to make it fundamentally
easier to connect external devices to PCs by replacing the multitude of connectors at the back of PCs, addressing the usability issues of existing interfaces,
and simplifying software configuration of all devices connected to USB, as well as permitting greater data rates for external devices. A team including Ajay
Bhatt worked on the standard at Intel; the first integrated circuits supporting USB were produced by Intel in 1995.
</item 88>

<item 89>
MS-DOS
MS - DOS (/ ˌɛmˌɛsˈdɒs / em - ess - DOSS; acronym for Microsoft Disk Operating System) is an operating system for x86 - based personal computers mostly
developed by Microsoft. Collectively, MS - DOS, its rebranding as IBM PC DOS, and some operating systems attempting to be compatible with MS - DOS, are
sometimes referred to as ``DOS ''(which is also the generic acronym for disk operating system). MS - DOS was the main operating system for IBM PC compatible
personal computers during the 1980s and the early 1990s, when it was gradually superseded by operating systems offering a graphical user interface (GUI), in
various generations of the graphical Microsoft Windows operating system.
</item 89>

<item 90>
Bob Ross
Robert Norman Ross (October 29, 1942 -- July 4, 1995) was an American painter, art instructor, and television host. He was the creator and host of The Joy of
Painting, an instructional television program that aired from 1983 to 1994 on PBS in the United States, and also aired in Canada, Latin America, and Europe.
Ross went from being a public television personality in the 1980s and 1990s to being an Internet celebrity in the 21st century, becoming popular with fans on
YouTube and many other websites after his death.
</item 90>

<item 91>
Holly Springs National Forest
The Holly Springs National Forest (HSNF) was established by the United States Forest Service on June 15, 1936 during the tenure of United States Department of
Agriculture Chief Forester Ferdinand A. Silcox. That same year, it was combined administratively with the Bienville, De Soto and Homochitto national forests,
known collectively as "National Forests in Mississippi." The Holly Springs Ranger District controls of Forest Service land, interspersed with of privately owned
properties, within the national forest's proclamation zone.
</item 91>

<item 92>
Xbox 360
The Xbox 360's advantage over its competitors was due to the release of high profile titles from both first party and third party developers. The 2007 Game
Critics Awards honored the platform with 38 nominations and 12 wins – more than any other platform. By March 2008, the Xbox 360 had reached a software attach
rate of 7.5 games per console in the US; the rate was 7.0 in Europe, while its competitors were 3.8 (PS3) and 3.5 (Wii), according to Microsoft. At the 2008
Game Developers Conference, Microsoft announced that it expected over 1,000 games available for Xbox 360 by the end of the year. As well as enjoying exclusives
such as additions to the Halo franchise and Gears of War, the Xbox 360 has managed to gain a simultaneous release of titles that were initially planned to be
PS3 exclusives, including Devil May Cry, Ace Combat, Virtua Fighter, Grand Theft Auto IV, Final Fantasy XIII, Tekken 6, Metal Gear Solid : Rising, and L.A.
Noire.
</item 92>

<item 93>
High-definition television
In 1981, the MUSE system was demonstrated for the first time in the United States, using the same 5:3 aspect ratio as the Japanese system. Upon visiting a
demonstration of MUSE in Washington, US President Ronald Reagan was impressed and officially declared it "a matter of national interest" to introduce HDTV to
the US.
</item 93>

<item 94>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 TBA January 20, 2017
(2017 - 01 - 20) TBA
</item 94>

<item 95>
Windows Phone 8.1
Windows Phone 8.1 is the third generation of Microsoft's Windows Phone mobile operating system, succeeding Windows Phone 8. Rolled out at Microsoft's Build
Conference in San Francisco, California, on April 2, 2014, it was released in final form to Windows Phone developers on April 14, 2014 and reached general
availability on August 4, 2014. All Windows Phones running Windows Phone 8 can be upgraded to Windows Phone 8.1, with release dependent on carrier rollout
dates.
</item 95>

<item 96>
Ann Arbor, Michigan
Ann Arbor was founded in 1824, named for wives of the village's founders and the stands of Bur Oak trees. The University of Michigan moved from Detroit to Ann
Arbor in 1837, and the city grew at a rapid rate in the early to mid-20th century. During the 1960s and 1970s, the city gained a reputation as a center for
left-wing politics. Ann Arbor became a focal point for political activism and served as a hub for the civil-rights movement and anti-Vietnam War movement, as
well as various student movements.
</item 96>

<item 97>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 97>

<item 98>
Windows 8
Windows 8 is available in three different editions, of which the lowest version, branded simply as Windows 8, and Windows 8 Pro, were sold at retail in most
countries, and as pre-loaded software on new computers. Each edition of Windows 8 includes all of the capabilities and features of the edition below it, and add
additional features oriented towards their market segments. For example, Pro added BitLocker, Hyper-V, the ability to join a domain, and the ability to install
Windows Media Center as a paid add-on. Users of Windows 8 can purchase a "Pro Pack" license that upgrades their system to Windows 8 Pro through Add features to
Windows. This license also includes Windows Media Center. Windows 8 Enterprise contains additional features aimed towards business environments, and is only
available through volume licensing. A port of Windows 8 for ARM architecture, Windows RT, is marketed as an edition of Windows 8, but was only included as
pre-loaded software on devices specifically developed for it.
</item 98>
=== END ITEM id=97b0e8aad4c586d6 ===

=== ITEM id=7848818465c94e87 ===
Gold sentences and facts:
Sentence 0: The Longest Night in Shanghai () is a 2007 film produced by Japan's Movie Eye Entertainment and directed by Chinese director Zhang Yibai. It is a rare collaboration between China and Japan.
  Fact 0.0: The Longest Night in Shanghai is a 2007 film.
  Fact 0.1: The Longest Night in Shanghai was produced by Japan's Movie Eye Entertainment.
  Fact 0.2: The Longest Night in Shanghai was directed by Chinese director Zhang Yibai.
  Fact 0.3: The Longest Night in Shanghai is a rare collaboration between China and Japan.
Sentence 1: On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message for the United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high security level assigned to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the U.S. Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United States, bringing the United States fully into World War II.
  Fact 1.0: The United States Congress declared war on the Empire of Japan on December 8, 1941.
  Fact 1.1: The declaration of war was Public Law 77-328, 55 Stat 795.
  Fact 1.2: The declaration of war was in response to Japan's surprise attack on Pearl Harbor the prior day.
  Fact 1.3: The declaration of war was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt.
  Fact 1.4: Japan had sent a message for the United States to its embassy in Washington earlier.
  Fact 1.5: The embassy had problems decoding the very long message.
  Fact 1.6: The declaration had a high security level, so only personnel with very high clearances could decode it, which slowed the process.
  Fact 1.7: The Japanese message was not delivered to the U.S. Secretary of State until after the Pearl Harbor attack.
  Fact 1.8: Following the U.S. declaration, Japan's allies Germany and Italy declared war on the United States.
  Fact 1.9: The declarations of war by Germany and Italy brought the United States fully into World War II.
Sentence 2: You Wenhui (; born October 20, 1979 in Shanghai) is a female Chinese beach volleyball player who competed in the 2004 Summer Olympics.
  Fact 2.0: You Wenhui was born on October 20, 1979, in Shanghai.
  Fact 2.1: You Wenhui is a female Chinese beach volleyball player.
  Fact 2.2: You Wenhui competed in the 2004 Summer Olympics.

Retrieved items:
<item 1>
Events leading to the attack on Pearl Harbor
Beginning in 1938, the U.S. adopted a succession of increasingly restrictive trade restrictions with Japan. This included terminating its 1911 commercial treaty
with Japan in 1939, further tightened by the Export Control Act of 1940. These efforts failed to deter Japan from continuing its war in China, or from signing
the Tripartite Pact in 1940 with Nazi Germany and Fascist Italy, officially forming the Axis Powers.
</item 1>

<item 2>
Declaration of war by the United States
The last time the United States declared war on any nation was in 1942, when war was declared against Axis - allied Hungary, Bulgaria, and Romania, because
President Franklin Roosevelt thought it was improper to engage in hostilities against a country without a declaration of war. Since then, every American
president has used military force without a declaration of war.
</item 2>

<item 3>
Military history of the United States during World War II
On 11 December 1941, Adolf Hitler and Nazi Germany declared war against the United States, the same day that the United States declared war on Germany and
Italy.
</item 3>

<item 4>
The Longest Night in Shanghai
The Longest Night in Shanghai () is a 2007 film produced by Japan's Movie Eye Entertainment and directed by Chinese director Zhang Yibai. It is a rare
collaboration between China and Japan.
</item 4>

<item 5>
United States declaration of war on Germany (1917)
On April 2, 1917, President Woodrow Wilson asked a special joint session of the United States Congress for a declaration of war against the German Empire.
Congress responded with the declaration on April 6.
</item 5>

<item 6>
United States declaration of war upon Germany (1941)
December 11, 1941, the United States Congress declared war upon Germany (Pub. L. 77 -- 331, Sess. 1, ch. 564, 55 Stat. 796), hours after Germany declared war on
the United States after the Japanese attack on Pearl Harbor. The vote was 88 -- 0 in the Senate and 393 -- 0 in the House.
</item 6>

<item 7>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message for the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high security level assigned
to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the U.S.
Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United States,
bringing the United States fully into World War II.
</item 7>

<item 8>
Pacific War
It is generally considered that the Pacific War began on 7/8 December 1941, on which date Japan invaded Thailand and attacked the British possessions of Malaya,
Singapore, and Hong Kong as well as the United States military bases in Hawaii, Wake Island, Guam and the Philippines. Some historians contend that the conflict
in Asia can be dated back to 7 July 1937 with the beginning of the Second Sino-Japanese War between the Empire of Japan and the Republic of China, or possibly
19 September 1931, beginning with the Japanese invasion of Manchuria. However, it is more widely accepted that the Pacific War itself started in early December
1941, with the Sino-Japanese War then becoming part of it as a theater of the greater World War II.[nb 9]
</item 8>

<item 9>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message to the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high - security level
assigned to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the
U.S. Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United
States, bringing the United States fully into World War II.
</item 9>

<item 10>
Military history of the United States during World War II
Following the attack on Pearl Harbor, President Roosevelt officially pronounced 7 December 1941, as ``a date which will live in infamy ''and asked for a
declaration of war on Japan before a joint session of Congress on 8 December 1941. The motion passed with only one vote against it, in both chambers. Just three
days later, on 11 December 1941 Adolf Hitler declared war on the United States, and had already remarked on the evening of the date of the Japanese attack
that`` We ca n't lose the war at all. We now have an ally which has never been conquered in 3,000 years''.
</item 10>
=== END ITEM id=7848818465c94e87 ===
