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

=== ITEM id=591a25a02e683f2f ===
Gold sentences and facts:
Sentence 0: Mac OS X , OS X , and macOS version information Version Codename Darwin version Processor support Application support Kernel Date announced Release date Most recent version Rhapsody Developer Release Grail1Z4 / Titan1U 32 - bit PowerPC 32 - bit PowerPC 32 - bit Unknown August 31 , 1997 DR2 ( May 14 , 1998 ) Mac OS X Server 1.0 Hera Unknown March 16 , 1999 1.2 v3 ( October 27 , 2000 ) Mac OS X Developer Preview Unknown May 11 , 1998 March 16 , 1999 DP4 ( April 5 , 2000 ) Mac OS X Public Beta Kodiak 1.2. 1 Unknown September 13 , 2000 N / A Mac OS X 10.0 Cheetah 1.3. 1 Unknown March 24 , 2001 10.0. 4 ( June 22 , 2001 ) Mac OS X 10.1 Puma 1.4. 1 / 5 July 18 , 2001 September 25 , 2001 10.1. 5 ( June 6 , 2002 ) Mac OS X 10.2 Jaguar 6 32 / 64 - bit PowerPC May 6 , 2002 August 24 , 2002 10.2. 8 ( October 3 , 2003 ) Mac OS X 10.3 Panther 7 32 / 64 - bit PowerPC June 23 , 2003 October 24 , 2003 10.3. 9 ( April 15 , 2005 ) Mac OS X 10.4 Tiger 8 32 / 64 - bit PowerPC and Intel 32 / 64 - bit PowerPC and Intel May 4 , 2004 April 29 , 2005 10.4. 11 ( November 14 , 2007 ) Mac OS X 10.5 Leopard 9 32 / 64 - bit PowerPC and Intel June 26 , 2006 October 26 , 2007 10.5. 8 ( August 5 , 2009 ) Mac OS X 10.6 Snow Leopard 10 32 / 64 - bit Intel 32 / 64 - bit Intel 32 - bit PowerPC 32 / 64 - bit June 9 , 2008 August 28 , 2009 10.6. 8 v1. 1 ( July 25 , 2011 ) Mac OS X 10.7 Lion 11 64 - bit Intel 32 / 64 - bit Intel October 20 , 2010 July 20 , 2011 10.7. 5 ( September 19 , 2012 ) OS X 10.8 Mountain Lion 12 64 - bit February 16 , 2012 July 25 , 2012 10.8. 5 ( 12F45 ) ( October 3 , 2013 ) OS X 10.9 Mavericks 13 June 10 , 2013 October 22 , 2013 10.9. 5 ( 13F1112 ) ( September 18 , 2014 ) OS X 10.10 Yosemite 14 June 2 , 2014 October 16 , 2014 10.10. 5 ( 14F27 ) ( August 13 , 2015 ) OS X 10.11 El Capitan 15 June 8 , 2015 September 30 , 2015 10.11. 6 ( 15G31 ) ( July 18 , 2016 ) macOS 10.12 Sierra 16 June 13 , 2016 September 20 , 2016 10.12. 6 ( 16G29 ) ( July 19 , 2017 ) macOS 10.13 High Sierra 17 June 5 , 2017 September 25 , 2017 10.13. 4 ( 17E199 ) ( March 29 , 2018 )
  Fact 0.0: Rhapsody Developer Release had the codenames Grail1Z4 and Titan1U
  Fact 0.1: Rhapsody Developer Release supported 32-bit PowerPC processors
  Fact 0.2: Rhapsody Developer Release applications were 32-bit PowerPC
  Fact 0.3: Rhapsody Developer Release was announced August 31, 1997
  Fact 0.4: The most recent Rhapsody Developer Release version is DR2 (May 14, 1998)
  Fact 0.5: Mac OS X Server 1.0 had the codename Hera
  Fact 0.6: Mac OS X Server 1.0 was released March 16, 1999
  Fact 0.7: The most recent Mac OS X Server 1.0 version is 1.2v3 (October 27, 2000)
  Fact 0.8: Mac OS X Developer Preview was announced May 11, 1998
  Fact 0.9: The most recent Mac OS X Developer Preview version is DP4 (April 5, 2000)
  Fact 0.10: Mac OS X Public Beta had the codename Kodiak
  Fact 0.11: Mac OS X Public Beta had Darwin version 1.2.1
  Fact 0.12: Mac OS X Public Beta was released September 13, 2000
  Fact 0.13: Mac OS X Public Beta has no most recent version listed (N/A)
  Fact 0.14: Mac OS X 10.0 had the codename Cheetah
  Fact 0.15: Mac OS X 10.0 had Darwin version 1.3.1
  Fact 0.16: Mac OS X 10.0 was released March 24, 2001
  Fact 0.17: The most recent Mac OS X 10.0 version is 10.0.4 (June 22, 2001)
  Fact 0.18: Mac OS X 10.1 had the codename Puma
  Fact 0.19: Mac OS X 10.1 had Darwin version 1.4.1 / 5
  Fact 0.20: Mac OS X 10.1 was announced July 18, 2001
  Fact 0.21: Mac OS X 10.1 was released September 25, 2001
  Fact 0.22: The most recent Mac OS X 10.1 version is 10.1.5 (June 6, 2002)
  Fact 0.23: Mac OS X 10.2 had the codename Jaguar
  Fact 0.24: Mac OS X 10.2 had Darwin version 6
  Fact 0.25: Mac OS X 10.2 supported 32-bit and 64-bit PowerPC processors
  Fact 0.26: Mac OS X 10.2 was announced May 6, 2002
  Fact 0.27: Mac OS X 10.2 was released August 24, 2002
  Fact 0.28: The most recent Mac OS X 10.2 version is 10.2.8 (October 3, 2003)
  Fact 0.29: Mac OS X 10.3 had the codename Panther
  Fact 0.30: Mac OS X 10.3 had Darwin version 7
  Fact 0.31: Mac OS X 10.3 supported 32-bit and 64-bit PowerPC processors
  Fact 0.32: Mac OS X 10.3 was announced June 23, 2003
  Fact 0.33: Mac OS X 10.3 was released October 24, 2003
  Fact 0.34: The most recent Mac OS X 10.3 version is 10.3.9 (April 15, 2005)
  Fact 0.35: Mac OS X 10.4 had the codename Tiger
  Fact 0.36: Mac OS X 10.4 had Darwin version 8
  Fact 0.37: Mac OS X 10.4 supported 32-bit and 64-bit PowerPC and Intel processors
  Fact 0.38: Mac OS X 10.4 was announced May 4, 2004
  Fact 0.39: Mac OS X 10.4 was released April 29, 2005
  Fact 0.40: The most recent Mac OS X 10.4 version is 10.4.11 (November 14, 2007)
  Fact 0.41: Mac OS X 10.5 had the codename Leopard
  Fact 0.42: Mac OS X 10.5 had Darwin version 9
  Fact 0.43: Mac OS X 10.5 supported 32-bit and 64-bit PowerPC and Intel processors
  Fact 0.44: Mac OS X 10.5 was announced June 26, 2006
  Fact 0.45: Mac OS X 10.5 was released October 26, 2007
  Fact 0.46: The most recent Mac OS X 10.5 version is 10.5.8 (August 5, 2009)
  Fact 0.47: Mac OS X 10.6 had the codename Snow Leopard
  Fact 0.48: Mac OS X 10.6 had Darwin version 10
  Fact 0.49: Mac OS X 10.6 supported 32-bit and 64-bit Intel processors
  Fact 0.50: Mac OS X 10.6 supported 32-bit PowerPC processors
  Fact 0.51: Mac OS X 10.6 was announced June 9, 2008
  Fact 0.52: Mac OS X 10.6 was released August 28, 2009
  Fact 0.53: The most recent Mac OS X 10.6 version is 10.6.8 v1.1 (July 25, 2011)
  Fact 0.54: Mac OS X 10.7 had the codename Lion
  Fact 0.55: Mac OS X 10.7 had Darwin version 11
  Fact 0.56: Mac OS X 10.7 supported 64-bit Intel processors
  Fact 0.57: Mac OS X 10.7 was announced October 20, 2010
  Fact 0.58: Mac OS X 10.7 was released July 20, 2011
  Fact 0.59: The most recent Mac OS X 10.7 version is 10.7.5 (September 19, 2012)
  Fact 0.60: OS X 10.8 had the codename Mountain Lion
  Fact 0.61: OS X 10.8 had Darwin version 12
  Fact 0.62: OS X 10.8 supported 64-bit Intel processors
  Fact 0.63: OS X 10.8 was announced February 16, 2012
  Fact 0.64: OS X 10.8 was released July 25, 2012
  Fact 0.65: The most recent OS X 10.8 version is 10.8.5 (12F45) (October 3, 2013)
  Fact 0.66: OS X 10.9 had the codename Mavericks
  Fact 0.67: OS X 10.9 had Darwin version 13
  Fact 0.68: OS X 10.9 was announced June 10, 2013
  Fact 0.69: OS X 10.9 was released October 22, 2013
  Fact 0.70: The most recent OS X 10.9 version is 10.9.5 (13F1112) (September 18, 2014)
  Fact 0.71: OS X 10.10 had the codename Yosemite
  Fact 0.72: OS X 10.10 had Darwin version 14
  Fact 0.73: OS X 10.10 was announced June 2, 2014
  Fact 0.74: OS X 10.10 was released October 16, 2014
  Fact 0.75: The most recent OS X 10.10 version is 10.10.5 (14F27) (August 13, 2015)
  Fact 0.76: OS X 10.11 had the codename El Capitan
  Fact 0.77: OS X 10.11 had Darwin version 15
  Fact 0.78: OS X 10.11 was announced June 8, 2015
  Fact 0.79: OS X 10.11 was released September 30, 2015
  Fact 0.80: The most recent OS X 10.11 version is 10.11.6 (15G31) (July 18, 2016)
  Fact 0.81: macOS 10.12 had the codename Sierra
  Fact 0.82: macOS 10.12 had Darwin version 16
  Fact 0.83: macOS 10.12 was announced June 13, 2016
  Fact 0.84: macOS 10.12 was released September 20, 2016
  Fact 0.85: The most recent macOS 10.12 version is 10.12.6 (16G29) (July 19, 2017)
  Fact 0.86: macOS 10.13 had the codename High Sierra
  Fact 0.87: macOS 10.13 had Darwin version 17
  Fact 0.88: macOS 10.13 was announced June 5, 2017
  Fact 0.89: macOS 10.13 was released September 25, 2017
  Fact 0.90: The most recent macOS 10.13 version is 10.13.4 (17E199) (March 29, 2018)
Sentence 1: macOS Screenshot of the macOS High Sierra desktop Developer Apple , Inc . Written in C++ Objective - C Swift OS family Macintosh , Unix Working state Current Source model Closed source ( with open source components ) Initial release March 24 , 2001 ; 17 years ago ( 2001 - 03 - 24 ) Latest release 10.13. 4 ( 17E202 ) ( April 24 , 2018 ; 2 days ago ( 2018 - 04 - 24 ) ) ( ± ) Latest preview 10.13. 5 beta 2 ( 17B45c ) ( April 17 , 2018 ; 9 days ago ( 2018 - 04 - 17 ) ) ( ± ) Marketing target Personal computing Available in 34 languages List of languages As of macOS Sierra : Arabic , Catalan , Croatian , Chinese ( Simplified ) , Chinese ( Traditional ) , Czech , Danish , Dutch , English , Finnish , French , German , Greek , Hebrew , Hungarian , Indonesian , Italian , Japanese , Korean , Malay , Norwegian , Polish , Portuguese ( Brazil ) , Portuguese ( Portugal ) , Romanian , Russian , Slovak , Spanish ( Mexico ) , Spanish ( Spain ) , Swedish , Thai , Turkish , Ukrainian , Vietnamese Update method Mac App Store ( 10.8 + ) Software Update ( 10.0 -- 10.7 ) Platforms x86 - 64 ( 10.4. 7 - present ) IA - 32 ( 10.4. 4 -- 10.6. 8 ; discontinued ) PowerPC ( 10.0 -- 10.5. 8 ; discontinued ) Kernel type Hybrid ( XNU ) Default user interface Graphical ( Aqua ) License Commercial software , proprietary software Preceded by Classic Mac OS Official website www.apple.com/macos Support status Supported
  Fact 1.0: macOS infobox: developer is Apple Inc.
  Fact 1.1: macOS is written in C++, Objective-C, and Swift
  Fact 1.2: macOS belongs to the Macintosh and Unix OS family
  Fact 1.3: macOS is a current working system
  Fact 1.4: macOS is closed source, with open source components
  Fact 1.5: macOS initial release was March 24, 2001
  Fact 1.6: Latest macOS release is 10.13.4 (17E202), April 24, 2018
  Fact 1.7: Latest macOS preview is 10.13.5 beta 2 (17B45c), April 17, 2018
  Fact 1.8: macOS marketing target is personal computing
  Fact 1.9: As of macOS Sierra, macOS is available in 34 languages: Arabic, Catalan, Croatian, Chinese (Simplified), Chinese (Traditional), Czech, Danish, Dutch, English, Finnish, French, German, Greek, Hebrew, Hungarian, Indonesian, Italian, Japanese, Korean, Malay, Norwegian, Polish, Portuguese (Brazil), Portuguese (Portugal), Romanian, Russian, Slovak, Spanish (Mexico), Spanish (Spain), Swedish, Thai, Turkish, Ukrainian, and Vietnamese
  Fact 1.10: macOS is updated through the Mac App Store for 10.8 and later
  Fact 1.11: macOS 10.0 to 10.7 were updated through Software Update
  Fact 1.12: macOS runs on x86-64 from 10.4.7 to present
  Fact 1.13: macOS ran on IA-32 from 10.4.4 to 10.6.8, now discontinued
  Fact 1.14: macOS ran on PowerPC from 10.0 to 10.5.8, now discontinued
  Fact 1.15: macOS kernel type is hybrid (XNU)
  Fact 1.16: macOS default user interface is graphical (Aqua)
  Fact 1.17: macOS license is commercial and proprietary software
  Fact 1.18: macOS is preceded by Classic Mac OS
  Fact 1.19: macOS official website is www.apple.com/macos
  Fact 1.20: macOS support status is supported
Sentence 2: macOS is the second major series of Macintosh operating systems . The first is colloquially called the `` classic '' Mac OS , which was introduced in 1984 , and the final release of which was Mac OS 9 in 1999 . The first desktop version , Mac OS X 10.0 , was released in March 2001 , with its first update , 10.1 , arriving later that year . After this , Apple began naming its releases after big cats , which lasted until OS X 10.8 Mountain Lion . Since OS X 10.9 Mavericks , releases have been named after landmarks in California . Apple shortened the name to `` OS X '' in 2012 and then changed it to `` macOS '' in 2016 , adopting the nomenclature that it uses for their other operating systems , iOS , watchOS , and tvOS . The latest version is macOS High Sierra , which was publicly released in September 2017 .
  Fact 2.0: macOS is the second major series of Macintosh operating systems
  Fact 2.1: The first series is colloquially called the classic Mac OS
  Fact 2.2: Classic Mac OS was introduced in 1984
  Fact 2.3: The final classic Mac OS release was Mac OS 9 in 1999
  Fact 2.4: The first desktop version of macOS was Mac OS X 10.0, released in March 2001
  Fact 2.5: Mac OS X 10.1 was the first update, arriving later in 2001
  Fact 2.6: After this, Apple named its releases after big cats, until OS X 10.8 Mountain Lion
  Fact 2.7: Since OS X 10.9 Mavericks, releases have been named after landmarks in California
  Fact 2.8: Apple shortened the name to OS X in 2012
  Fact 2.9: Apple changed the name to macOS in 2016
  Fact 2.10: The name change adopted the nomenclature Apple uses for iOS, watchOS, and tvOS
  Fact 2.11: The latest version is macOS High Sierra
  Fact 2.12: macOS High Sierra was publicly released in September 2017

Retrieved items:
<item 1>
macOS
Apple has released this family of software as a free and open source operating system named Darwin . On top of Darwin , Apple layered a number of components ,
including the Aqua interface and the Finder , to complete the GUI - based operating system which is macOS . With its original introduction as Mac OS X , the
system brought a number of new capabilities to provide a more stable and reliable platform than its predecessor , the classic Mac OS . For example , pre-emptive
multitasking and memory protection improved the system 's ability to run multiple applications simultaneously without them interrupting or corrupting each other
. Many aspects of macOS 's architecture are derived from OPENSTEP , which was designed to be portable , to ease the transition from one platform to another .
For example , NeXTSTEP was ported from the original 68k - based NeXT workstations to x86 and other architectures before NeXT was purchased by Apple , and
OPENSTEP was later ported to the PowerPC architecture as part of the Rhapsody project . Prior to macOS High Sierra , and on drives other than solid state drives
( SSDs ) , the default file system is HFS+ , which it inherited from the classic Mac OS .
</item 1>

<item 2>
macOS
June 23 , 2003 . Retrieved January 2 , 2018 . Jump up ^ `` Steve Jobs to Kick Off Apple 's Worldwide Developers Conference 2004 with Preview of Mac OS X ``
Tiger '' '' ( Press release ) . Apple . Retrieved January 2 , 2018 . Jump up ^ `` Apple Executives to Preview Mac OS X `` Leopard '' at WWDC 2006 Keynote '' (
Press release ) . Apple . Retrieved January 2 , 2018 . Jump up ^ `` Road to Mac OS X Snow Leopard : 64 - bit to the Kernel '' . AppleInsider . October 28 , 2008
. Retrieved September 28 , 2015 . Jump up ^ `` Apple Previews Mac OS X Snow Leopard to Developers '' ( Press release ) . Apple . June 9 , 2008 . Retrieved
January 2 , 2018 . Jump up ^ `` Apple Gives Sneak Peek of Mac OS X Lion '' ( Press release ) . Apple . October 20 , 2010 . Retrieved January 2 , 2018 .
</item 2>

<item 3>
macOS
8 ; discontinued ) PowerPC ( 10.0 -- 10.5. 8 ; discontinued ) Kernel type Hybrid ( XNU ) Default user interface Graphical ( Aqua ) License Commercial software ,
proprietary software Preceded by Classic Mac OS Official website www.apple.com/macos Support status Supported macOS ( / ˌmækoʊˈɛs / ; previously Mac OS X , then
OS X ) is a series of graphical operating systems developed and marketed by Apple Inc. since 2001 . It is the primary operating system for Apple 's Mac family
of computers . Within the market of desktop , laptop and home computers , and by web usage , it is the second most widely used desktop OS , after Microsoft
Windows . macOS is the second major series of Macintosh operating systems . The first is colloquially called the `` classic '' Mac OS , which was introduced in
1984 , and the final release of which was Mac OS 9 in 1999 . The first desktop version , Mac OS X 10.0 , was released in March 2001 , with its first update ,
10.1 , arriving later that year .
</item 3>

<item 4>
macOS
5 ( 12F45 ) ( October 3 , 2013 ) OS X 10.9 Mavericks 13 June 10 , 2013 October 22 , 2013 10.9. 5 ( 13F1112 ) ( September 18 , 2014 ) OS X 10.10 Yosemite 14 June
2 , 2014 October 16 , 2014 10.10. 5 ( 14F27 ) ( August 13 , 2015 ) OS X 10.11 El Capitan 15 June 8 , 2015 September 30 , 2015 10.11. 6 ( 15G31 ) ( July 18 ,
2016 ) macOS 10.12 Sierra 16 June 13 , 2016 September 20 , 2016 10.12. 6 ( 16G29 ) ( July 19 , 2017 ) macOS 10.13 High Sierra 17 June 5 , 2017 September 25 ,
2017 10.13.
</item 4>

<item 5>
macOS
IDG Consumer & SMB , Inc . ISBN 9781937821388 . Jump up ^ Davis , Jim ( May 11 , 1998 ) . `` OS X is the future for Apple '' . CNET . Retrieved July 17 , 2013 .
Jump up ^ Steven Borden - Weill ( April 15 , 2011 ) . `` Kodiak to Lion : 10 years of Mac OS X '' . Network World . Jump up ^ `` Apple Previews Next Version of
Mac OS X '' ( Press release ) . Apple . July 18 , 2001 . Retrieved January 2 , 2018 . Jump up ^ `` Apple Previews `` Jaguar '' , the Next Major Release of Mac
OS X '' ( Press release ) . Apple . May 6 , 2002 . Retrieved January 2 , 2018 . Jump up ^ `` Apple Previews Mac OS X `` Panther '' '' ( Press release ) . Apple
. June 23 , 2003 . Retrieved January 2 , 2018 .
</item 5>

<item 6>
macOS
Jump up ^ Ha , Anthony ( June 10 , 2013 ) . `` Apple Has A New , California - Based Naming Scheme For OS X , Starting With OS X Mavericks '' . TechCrunch .
Retrieved June 10 , 2013 . Jump up ^ macOS Server -- Mac App Store ^ Jump up to : `` Mac OS X Version 10.5 on Intel - based Macintosh computers '' . The Open
Group . Retrieved December 4 , 2014 . Jump up ^ `` Mac OS X Version 10.6 on Intel - based Macintosh computers '' . The Open Group . Retrieved December 4 , 2014
. Jump up ^ `` Apple technology brief on UNIX '' ( PDF ) . Apple . Retrieved November 5 , 2008 . Jump up ^ `` Mac OS X Version 10.8 on Intel - based Macintosh
computers '' . The Open Group . Retrieved December 4 , 2014 . Jump up ^ `` OS X Version 10.9 on Intel - based Macintosh computers '' . The Open Group .
Retrieved December 4 , 2014 .
</item 6>

<item 7>
macOS
Throughout the early 1990s , Apple had tried to create a `` next - generation '' OS to succeed its classic Mac OS through the Taligent , Copland and Gershwin
projects , but all of them were eventually abandoned . This led Apple to purchase NeXT in 1996 , allowing NeXTSTEP , then called OPENSTEP , to serve as the
basis for Apple 's next generation operating system . This purchase also led to Steve Jobs returning to Apple as an interim , and then the permanent CEO ,
shepherding the transformation of the programmer - friendly OPENSTEP into a system that would be adopted by Apple 's primary market of home users and creative
professionals . The project was first code named `` Rhapsody '' and then officially named Mac OS X . Mac OS X Launch of Mac OS X Mac OS X was originally
presented as the tenth major version of Apple 's operating system for Macintosh computers ; current versions of macOS retain the major version number `` 10 '' .
Previous Macintosh operating systems ( versions of the classic Mac OS ) were named using Arabic numerals , as with Mac OS 8 and Mac OS 9 .
</item 7>

<item 8>
macOS
After this , Apple began naming its releases after big cats , which lasted until OS X 10.8 Mountain Lion . Since OS X 10.9 Mavericks , releases have been named
after landmarks in California . Apple shortened the name to `` OS X '' in 2012 and then changed it to `` macOS '' in 2016 , adopting the nomenclature that it
uses for their other operating systems , iOS , watchOS , and tvOS . The latest version is macOS High Sierra , which was publicly released in September 2017 .
Between 1999 and 2009 , Apple sold a separate series of operating systems called Mac OS X Server . The initial version , Mac OS X Server 1.0 , was released in
1999 with a user interface similar to Mac OS 8.5 . After this , new versions were introduced concurrently with the desktop version of Mac OS X . Beginning with
Mac OS X 10.7 Lion , the server functions were made available as a separate package on the Mac App Store . macOS is based on technologies developed between 1985
and 1997 at NeXT , a company that Apple co-founder Steve Jobs created after leaving the company .
</item 8>

<item 9>
macOS
Similar to Mac OS X 10.6 Snow Leopard , Apple described this release as containing `` refinements to the Mac experience '' and `` improvements to system
performance '' rather than new features . Refinements include public transport built into the Maps application , GUI improvements to the Notes application ,
adopting San Francisco as the system font for clearer legibility , and the introduction of System Integrity Protection . The Metal API , first introduced in iOS
8 , was also included in this operating system for `` all Macs since 2012 '' . MacOS 10.12 Sierra Main article : macOS Sierra macOS 10.12 Sierra was released to
the public on September 20 , 2016 . New features include the addition of Siri , Optimized Storage , and updates to Photos , Messages , and iTunes . MacOS 10.13.
High Sierra Main article : macOS High Sierra The fall release of macOS 10.13 High Sierra was announced on June 5 , 2017 at Apple 's WWDC event . On September 12
, 2017 at Apple 's iPhone event , they announced its release to be September 25 , 2017 .
</item 9>

<item 10>
macOS
MacOS - Wikipedia MacOS Jump to : navigation , search This article is about the current Apple operating system for Mac computers . For pre-2001 versions , see
Classic Mac OS . `` OSX '' and `` OS X '' redirect here . For other uses , see OSX ( disambiguation ) . macOS Screenshot of the macOS High Sierra desktop
Developer Apple , Inc . Written in C++ Objective - C Swift OS family Macintosh , Unix Working state Current Source model Closed source ( with open source
components ) Initial release March 24 , 2001 ; 17 years ago ( 2001 - 03 - 24 ) Latest release 10.13. 4 ( 17E202 ) ( April 24 , 2018 ; 2 days ago ( 2018 - 04 -
24 ) ) ( ± ) Latest preview 10.13.
</item 10>

<item 11>
macOS
Apple 's 2015 update , OS X 10.11 El Capitan , was announced to focus specifically on stability and performance improvements . MacOS In 2016 , with the release
of macOS 10.12 Sierra , the name was changed from OS X to macOS to streamline it with the branding of Apple 's other primary operating systems : iOS , watchOS ,
and tvOS . macOS 10.12 Sierra 's main features are the introduction of Siri to macOS , Optimized Storage , improvements to included applications , and greater
integration with Apple 's iPhone and Apple Watch . The Apple File System ( APFS ) was announced at the Apple Worldwide Developers Conference in 2016 as a
replacement for HFS+ , a highly criticized file system . At the 2017 Worldwide Developers Conference Apple previewed macOS 10.13 High Sierra . It uses APFS ,
rather than HFS+ , on solid state drives . Architecture Main article : Architecture of macOS At macOS 's core is a POSIX compliant operating system built on top
of the XNU kernel , with standard Unix facilities available from the command line interface . Apple has released this family of software as a free and open
source operating system named Darwin .
</item 11>

<item 12>
macOS
0 ) Puma ( 10.1 ) Jaguar ( 10.2 ) Panther ( 10.3 ) Tiger ( 10.4 ) Leopard ( 10.5 ) Snow Leopard ( 10.6 ) Lion ( 10.7 ) Mountain Lion ( 10.8 ) Mavericks ( 10.9 )
Yosemite ( 10.10 ) El Capitan ( 10.11 ) Sierra ( 10.12 ) High Sierra ( 10.13 ) Applications ( show ) Automator Calculator Calendar Chess Contacts Dashboard
Dictionary DVD Player FaceTime Finder Grapher iTunes ( version history ) Mac App Store Mail Messages Photo Booth Preview QuickTime Safari ( version history )
Stickies TextEdit Utilities ( show ) Activity Monitor AirPort Utility Archive Utility Audio MIDI Setup Bluetooth File Exchange ColorSync Console Crash Reporter
DigitalColor Meter Directory Utility DiskImageMounter Disk Utility Font Book Grab Help Viewer Image Capture Installer Keychain Access Migration Assistant
Network Utility ODBC Administrator Remote Install Mac OS X Screen Sharing System Preferences System Information Terminal Universal Access VoiceOver Related (
show ) Classic Mac OS Copland NeXTSTEP Rhapsody Darwin Contents ( hide ) 1 History 1.1 Development 1.2 Mac OS X 1.2.
</item 12>

<item 13>
macOS
12 OS X 10.10 Yosemite 4.13 OS X 10.11 El Capitan 4.14 macOS 10.12 Sierra 4.15 macOS 10.13 High Sierra 5 Reception 5.1 Usage share 5.2 Malware and spyware 5.3
Promotion 6 See also 7 References 8 External links History Development Simplified history of Unix - like operating systems Main article : History of macOS The
heritage of what would become macOS had originated at NeXT , a company founded by Steve Jobs following his departure from Apple in 1985 . There , the Unix -
like NeXTSTEP operating system was developed , and then launched in 1989 . The kernel of NeXTSTEP is based upon the Mach kernel , which was originally developed
at Carnegie Mellon University , with additional kernel layers and low - level user space code derived from parts of BSD . Its graphical user interface was built
on top of an object - oriented GUI toolkit using the Objective - C programming language .
</item 13>

<item 14>
macOS
. Apple . July 15 , 2004 . Retrieved December 20 , 2006 . The current version of Mac OS is Mac OS X ( pronounced `` Mac O-S ten '' ) . Jump up ^ Siracusa , John
( March 24 , 2006 ) . `` Five years of Mac OS X '' . Ars Technica . Condé Nast Digital . Retrieved April 15 , 2009 . Even Steve Jobs still says `` ecks ''
instead of `` ten '' sometimes . Jump up ^ Kelly , Spencer ( February 26 , 2011 ) . Click - BBC TV programme . BBC . Retrieved March 20 , 2011 . Of course X /
ɛks / does mean 10 , but anyone who used to poke around on Unix systems will know that in those days anything Unix had an X ( ˈɛks ) in it , and OS Ten is
written OS X ( ˈɛks ) in honour of the fact that it is based on UNIX , unlike its predecessors .
</item 14>

<item 15>
macOS
January 21 , 2009 . Retrieved January 29 , 2009 . Jump up ^ `` XProtect Explained : How Your Mac 's Built - in Anti-malware Software Works '' . How - To Geek .
May 18 , 2015 . Jump up ^ Nudd , Tim . `` Apple 's Get a Mac campaign '' . AdWeek . Retrieved 2 December 2015 . Jump up ^ Arthur , Charles . `` Apple tweaks
Microsoft over Vista ad spending '' . The Guardian . Retrieved 2 December 2015 . External links macOS -- official site macOS History Architecture Components
Technologies Server Software Versions Server 1.0 Hera Public Beta Kodiak 10.0 Cheetah 10.1 Puma 10.2 Jaguar 10.3 Panther 10.4 Tiger 10.5 Leopard 10.6 Snow
Leopard 10.7 Lion 10.8 Mountain Lion 10.9 Mavericks 10.10 Yosemite 10.11 El Capitan 10.12 Sierra 10.13 High Sierra Applications Automator Calculator Calendar
Chess Contacts Dashboard Dictionary DVD Player FaceTime Finder Game Center Grapher iTunes ( version history )
</item 15>

<item 16>
macOS
With increasing popularity of the internet , Apple offered additional online services , including the . Mac , MobileMe and most recently iCloud products . It
later began selling third - party applications through the Mac App Store . Newer versions of Mac OS X also included modifications to the general interface ,
moving away from the striped gloss and transparency of the initial versions . Some applications began to use a brushed metal appearance , or non-pinstriped
titlebar appearance in version 10.4 . In Leopard , Apple announced a unification of the interface , with a standardized gray - gradient window style . In 2006 ,
the first Intel Macs released used a specialized version of Mac OS X 10.4 Tiger . A key development for the system was the announcement and release of the
iPhone from 2007 onwards . While Apple 's previous iPod media players used a minimal operating system , the iPhone used an operating system based on Mac OS X ,
which would later be called `` iPhone OS '' and then iOS . The simultaneous release of two operating systems based on the same frameworks placed tension on
Apple , which cited the iPhone as forcing it to delay Mac OS X 10.5 Leopard .
</item 16>

<item 17>
macOS
Left to right : Cheetah / Puma ( 1 ) , Jaguar ( 2 ) , Panther ( 3 ) , Tiger ( 4 ) , Leopard ( 5 ) , Snow Leopard ( 6 ) , Lion ( 7 ) , Mountain Lion ( 8 ) ,
Mavericks ( 9 ) , Yosemite ( 10 ) , El Capitan ( 11 ) , Sierra ( 12 ) High Sierra ( 13 ) . Mac OS X , OS X , and macOS version information Version Codename
Darwin version Processor support Application support Kernel Date announced Release date Most recent version Rhapsody Developer Release Grail1Z4 / Titan1U 32 -
bit PowerPC 32 - bit PowerPC 32 - bit Unknown August 31 , 1997 DR2 ( May 14 , 1998 ) Mac OS X Server 1.0 Hera Unknown March 16 , 1999 1.2 v3 ( October 27 , 2000
) Mac OS X Developer Preview Unknown May 11 , 1998 March 16 , 1999 DP4 ( April 5 , 2000 ) Mac OS X Public Beta Kodiak 1.2.
</item 17>

<item 18>
macOS
That year , Apple removed the head of OS X development , Scott Forstall , and design was changed towards a more minimal direction . Apple 's new user interface
design , using deep color saturation , text - only buttons and a minimal , ' flat ' interface , was debuted with iOS 7 in 2013 . With OS X engineers reportedly
working on iOS 7 , the version released in 2013 , OS X 10.9 Mavericks , was something of a transitional release , with some of the skeuomorphic design removed ,
while most of the general interface of Mavericks remained unchanged . The next version , OS X 10.10 Yosemite , adopted a design similar to iOS 7 but with
greater complexity suitable for an interface controlled with a mouse . From 2012 onwards , the system has shifted to an annual release schedule similar to that
of iOS . It also steadily cut the cost of updates from Snow Leopard onwards , before removing upgrade fees altogether from 2013 onwards . Some journalists and
third - party software developers have suggested that this decision , while allowing more rapid feature release , meant less opportunity to focus on stability ,
with no version of OS X recommendable for users requiring stability and performance above new features .
</item 18>

<item 19>
macOS
archive.arstechnica.com . Retrieved 2017 - 04 - 29 . Jump up ^ Williams , Justin ( 2008 - 03 - 11 ) . Getting StartED with Mac OS X Leopard . Apress . ISBN
9781430205197 . Jump up ^ `` Apple Cease - And - Desists Stupidity Leak '' . Slashdot. 2001 . Retrieved November 5 , 2008 . Jump up ^ `` Apple Makes Mac OS X
the Default Operating System on All Macs '' ( Press release ) . Apple . January 7 , 2002 . Retrieved January 2 , 2018 . Jump up ^ `` Jaguar `` Unleashed '' at
10 : 20 pm Tonight '' ( Press release ) . Apple . August 23 , 2002 . Retrieved January 2 , 2018 . Jump up ^ The headline of the press release mention `` Jaguar
'' , while the codename was not mentioned for earlier versions . See Apple 's `` Jaguar '' press release , compared to their Mac OS X v10.
</item 19>

<item 20>
macOS
MacRumors . Jump up ^ `` macOS High Sierra 10.13. 4 ( 17E202 ) - Releases '' . Apple Developer . Apple Inc . April 24 , 2018 . Jump up ^ Juli Clover ( April 17
, 2018 ) . `` Apple Seeds Second Beta of macOS High Sierra 10.13. 5 to Developers '' . MacRumors . Retrieved April 18 , 2018 . Jump up ^ `` macOS High Sierra
10.13. 5 beta ( 17B45c ) - Releases - Apple Developer '' . developer.apple.com. April 17 , 2018 . Retrieved April 18 , 2018 . ^ Jump up to : `` macOS -- How to
Upgrade -- Apple '' . Apple . Retrieved September 28 , 2016 . Jump up ^ Apple Events - WWDC Keynote June 2016 . Event occurs at 36 : 28 . Jump up ^ `` Desktop
Operating System Market Share '' . Net Applications . Jump up ^ `` Top 8 Operating Systems from Sept 2011 to Aug 2015 '' .
</item 20>
=== END ITEM id=591a25a02e683f2f ===

=== ITEM id=189ace74d3d10384 ===
Gold sentences and facts:
Sentence 0: Symphony No. 40 in G minor , KV. 550 was written by Wolfgang Amadeus Mozart in 1788 . It is sometimes referred to as the `` Great G minor symphony '' , to distinguish it from the `` Little G minor symphony '' , No. 25 . The two are the only extant minor key symphonies Mozart wrote .
  Fact 0.0: Symphony No. 40 in G minor, KV. 550 was written by Wolfgang Amadeus Mozart.
  Fact 0.1: Symphony No. 40 in G minor, KV. 550 was written in 1788.
  Fact 0.2: Symphony No. 40 in G minor, KV. 550 is sometimes referred to as the 'Great G minor symphony'.
  Fact 0.3: The Great G minor symphony is distinguished from the 'Little G minor symphony', No. 25.
  Fact 0.4: Symphony No. 40 and the Little G minor symphony, No. 25, are the only extant minor key symphonies Mozart wrote.

Retrieved items:
<item 1>
Symphony No. 40 (Mozart)
See media help . Notes ( edit ) Jump up ^ A possible exception is the so - called `` Odense Symphony '' , whose attribution to Mozart is doubtful ; see Mozart
symphonies of spurious or doubtful authenticity . Jump up ^ Heartz 2009 , p. 207 . ^ Jump up to : Deutsch 1965 , p. 320 . Jump up ^ Clements , Andrew ( 23 July
2014 ) . `` Mozart : The Last Symphonies review -- a thrilling journey through a tantalising new theory '' . The Guardian . Jump up ^ Zaslaw 1983 , p. 10 . Jump
up ^ See Zaslaw ( 1983 , p. 10 ) , Swafford ( 1997 , p. 287 ) , and ( 1 ) . Jump up ^ For discussion of claims of this sort , see Zaslaw 1994 ; the quotation
from Einstein is taken from this source .
</item 1>

<item 2>
Symphony No. 40 (Mozart)
74g K. 81 K. 95 K. 97 K. 75 K. 98 K. 111 + 120 K. 96 K. 161 K. 135 + 61h K. 196 + 121 K. 208 + 102 Numbered No. 1 ( K. 16 ) No. 2 ( K. 17 ) No. 3 ( K. 18 ) No.
4 ( K. 19 ) No. 5 ( K. 22 ) No. 6 ( K. 43 ) No. 7 ( K. 45 ) No. 8 ( K. 48 ) No. 9 ( K. 73 ) No. 10 ( K. 74 ) No. 11 ( K. 84 ) No. 12 ( K. 110 ) No. 13 ( K. 112
) No. 14 ( K. 114 ) No. 15 ( K. 124 ) No. 16 ( K. 128 ) No. 17 ( K. 129 ) No. 18 ( K. 130 ) No.
</item 2>

<item 3>
Symphony No. 40 (Mozart)
These include : Dresden , 14 April 1789 , during Mozart 's Berlin journey Leipzig , 12 May 1789 , on the same trip Frankfurt , 15 October 1790 Copies survive of
a poster for a concert given by the Tonkünstlersocietät ( Society of Musicians ) 17 April 1791 in the Burgtheater in Vienna , conducted by Mozart 's colleague
Antonio Salieri . The first item on the program was billed as `` A Grand Symphony composed by Herr Mozart '' . Most important is the fact that Mozart revised
his symphony ( see above ) . As Zaslaw says , this `` demonstrates that ( the symphony ) was performed , for Mozart would hardly have gone to the trouble of
adding the clarinets and rewriting the flutes and oboes to accommodate them , had he not had a specific performance in view '' . The orchestra for the 1791
Vienna concert included the clarinetist brothers Anton and Johann Nepomuk Stadler ; which , as Zaslaw points out , limits the possibilities to just the 39th and
40th symphonies .
</item 3>

<item 4>
Symphony No. 40 (Mozart)
Passage quoted may be viewed on line at Google Books : ( 5 ) . Schoenberg , Arnold ( 1954 , rvs. 1969 ) . Structural Functions of Harmony . New York : W.W.
Norton & Company . Analyzes the wide - ranging development sections of both outer movements at some length . Swafford , Jan ( 1997 ) . Johannes Brahms : A
Biography . New York : Alfred A. Knopf . Zaslaw , Neal ( 1983 ) . Introductory notes to a recording of the 31st and 40th Symphonies made by Christopher Hogwood
and the Academy of Ancient Music , Oiseau - Lyre 410 - 197 - 2 . Zaslaw , Neal ( 1994 ) . `` Mozart as Working Stiff '' . In James M. Morris , ed . On Mozart ,
. Washington : Woodrow Wilson Center Press . Zaslaw , Neal , and William Cowdery ( 1990 ) .
</item 4>

<item 5>
Symphony No. 40 (Mozart)
17 ( K. 129 ) No. 18 ( K. 130 ) No. 19 ( K. 132 ) No. 20 ( K. 133 ) No. 21 ( K. 134 ) No. 22 ( K. 162 ) No. 23 ( K. 181 ) No. 24 ( K. 182 ) No. 25 ( K. 183 )
No. 26 ( K. 184 ) No. 27 ( K. 199 ) No. 28 ( K. 200 ) No. 29 ( K. 201 ) No. 30 ( K. 202 ) No. 31 ( K. 297 , Paris ) No. 32 ( K. 318 ) No. 33 ( K. 319 ) No. 34 (
K. 338 ) No. 35 ( K. 385 , Haffner ) No. 36 ( K. 425 , Linz ) No. 37 ( K. 444 ) No. 38 ( K. 504 , Prague ) No. 39 ( K. 543 ) No.
</item 5>

<item 6>
Symphony No. 40 (Mozart)
Mozart : A Documentary Biography . Stanford , CA : Stanford University Press . Heartz , Daniel ( 2009 ) . Mozart , Haydn and Early Beethoven , 1781 -- 1802 .
New York : W.W. Norton & Company . Extracts on line at Google Books : ( 3 ) . Hopkins , Antony ( 1981 ) . The Nine Symphonies of Beethoven . Heineman . James ,
Burnett ( 1967 ) . An Adventure in Music . London : Baker . Retrieved 25 September 2016 . Nottebohm , Gustav ( 1887 ) . Zweite Beethoviana . Leipzig : C.F.
Peters . Available on line : ( 4 ) Rosen , Charles ( 1997 ) . The Classical Style : Haydn , Mozart , Beethoven , expanded edition . New York and London : W.W.
Norton & Company . Passage quoted may be viewed on line at Google Books : ( 5 ) .
</item 6>

<item 7>
Symphony No. 40 (Mozart)
The work is in four movements , in the usual arrangement for a classical - style symphony ( fast movement , slow movement , minuet , fast movement ) : Molto
allegro , Andante , Menuetto . Allegretto -- Trio , Finale . Allegro assai , The first movement begins darkly , not with its first theme but with accompaniment
, played by the lower strings with divided violas . The technique of beginning a work with an accompaniment figure was later used by Mozart in his last piano
concerto ( KV. 595 ) and later became a favourite of the Romantics ( examples include the openings of Mendelssohn 's Violin Concerto and Sergei Rachmaninoff 's
Third Piano Concerto ) . The first theme is as follows . The second movement is a lyrical work in time . It is in the subdominant key of the relative major of G
minor ( B ♭ major ) : E ♭ major .
</item 7>

<item 8>
Symphony No. 40 (Mozart)
Some commentators go further , suggesting that Mozart wrote the symphony ( and its companions , Nos. 39 and 41 ) without even intending it to be performed , but
rather for posterity ; as ( to use Alfred Einstein 's words ) , an `` appeal to eternity '' . Modern scholarship suggests that these conjectures are not correct
. First , in a recently discovered 10 July 1802 letter by the musician Johann Wenzel ( 1762 -- 1831 ) to the publisher Ambrosius Kühnel in Leipzig , Wenzel
refers to a performance of the symphony at the home of Baron Gottfried van Swieten with Mozart present , but the execution was so poor that the composer had to
leave the room . There is strong circumstantial evidence for other , probably better , performances . On several occasions between the composition of the
symphony and the composer 's death , symphony concerts were given featuring Mozart 's music for which copies of the program have survived , announcing a
symphony unidentified by date or key .
</item 8>

<item 9>
Symphony No. 40 (Mozart)
Nikolaus Harnoncourt conjectured that Mozart composed the three symphonies as a unified work , pointing , among other things , to the fact that the Symphony No.
40 , as the middle work , has no introduction ( unlike No. 39 ) and does not have a finale of the scale of No. 41 's . The 40th symphony exists in two versions
, differing primarily in that one includes parts for a pair of clarinets ( with suitable adjustments made in the other wind parts ) . Most likely , the clarinet
parts were added in a revised version . The autograph scores of both versions were acquired in the 1860s by Johannes Brahms , who later donated the manuscripts
to the Gesellschaft der Musikfreunde in Vienna , where they reside today . Premiere ( edit ) As Neal Zaslaw has pointed out , writers on Mozart have often
suggested -- or even asserted -- that Mozart never heard his 40th Symphony performed . Some commentators go further , suggesting that Mozart wrote the symphony
( and its companions , Nos.
</item 9>

<item 10>
Symphony No. 40 (Mozart)
page was last edited on 13 February 2018 , at 16 : 41 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may
apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a
non-profit organization . About Wikipedia
</item 10>

<item 11>
Symphony No. 40 (Mozart)
504 , Prague ) No. 39 ( K. 543 ) No. 40 ( K. 550 ) No. 41 ( K. 551 , Jupiter ) Lost K. 19b K. 66c K. 66d K. 66e K. Anh. C 11.07 K. Anh. C 11.08 No. 2 now
attributed to Leopold Mozart . No. 3 now attributed to Carl Friedrich Abel . No. 37 now attributed to Michael Haydn . List of symphonies by Wolfgang Amadeus
Mozart List of spurious / doubtful Mozart symphonies LCCN : n81018421 GND : 300111150 BNF : cb13915276b ( data ) Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Symphony_No._40_(Mozart)&oldid=825476175 '' Categories : Symphonies by Wolfgang Amadeus Mozart 1788 compositions
Compositions in G minor Hidden categories : All articles with specifically marked weasel - worded phrases Articles with specifically marked weasel - worded
phrases from
</item 11>

<item 12>
Symphony No. 40 (Mozart)
Zaslaw adds : `` The version without clarinets must also have been performed , for the reorchestrated version of two passages in the slow movement , which
exists in Mozart 's hand , must have resulted from his having heard the work and discovered an aspect needing improvement '' . Regarding the concerts for which
the Symphony was originally intended when it was composed in 1788 , Otto Erich Deutsch suggests that Mozart was preparing to hold a series of three `` Concerts
in the Casino '' , in a new casino in the Spiegelgasse owned by Philipp Otto . Mozart even sent a pair of tickets for this series to his friend Michael Puchberg
. But it seems impossible to determine whether the concert series was held , or was cancelled for lack of interest . Zaslaw suggests that only the first of the
three concerts was actually held . The Music ( edit ) The symphony is scored ( in its revised version ) for flute , 2 oboes , 2 clarinets , 2 bassoons , 2 horns
, and strings .
</item 12>

<item 13>
Symphony No. 40 (Mozart)
40 The apartment where Mozart wrote his last three Symphonies : Michael Lorenz , `` Mozart 's Apartment on the Alsergrund '' Article online Wolfgang Amadeus
Mozart Biography Biographies Birthplace Grand tour Name Nationality Scatology Smallpox Italy Berlin Prague Death Music Köchel catalogue List of compositions
Concert arias , songs , canons Dances Horn concertos Masses Operas Piano concertos Works for solo piano Sonatas Symphonies Compositional method Family Leopold
Mozart Anna Maria Mozart Maria Anna Mozart ( Nannerl ) Constanze Mozart Maria Anna Thekla Mozart ( Bäsle ) Franz Xaver Wolfgang Mozart Karl Thomas Mozart Johann
Georg Mozart Joseph Lange Cäcilia Weber Josepha Weber Aloysia Weber Sophie Weber Georg Nissen Family trees Influences Beethoven Catholic Church Freemasonry
Haydn Salieri Related Mozart in popular culture Book ( hide ) Symphonies by Wolfgang Amadeus Mozart Unnumbered K. 16a ( Odense ) K. 19a K. 45a ( Old Lambach )
K. 76 K. 45b K. 74g K. 81 K. 95 K. 97 K.
</item 13>

<item 14>
Symphony No. 40 (Mozart)
334 . Jump up ^ Hopkins 1981 . Jump up ^ Nottebohm 1887 , p. 531 . Jump up ^ Zaslaw and Cowdery 1990 , p. 210 . Jump up ^ See No. 38 , the aria `` Erblicke hier
, bethörter Mensch '' . Source : Zaslaw and Cowdery 1990 , p. 210 ) . Jump up ^ `` Wolfgang Amadeus Mozart - Symphony in G Minor '' . Discography of American
Historical Recordings . References ( edit ) Biba , Otto ( 2009 ) . `` Kommentar '' , Wolfgang Amadeus Mozart . Sinfonie g - moll , KV 550 . Autographe Partitur
. Erste und zweite Fassung . Faksimile - Ausgabe . Gesellschaft der Musikfreunde in Wien , p. 8 . Deutsch , Otto Erich ( 1965 ) . Mozart : A Documentary
Biography . Stanford , CA : Stanford University Press .
</item 14>

<item 15>
Symphony No. 40 (Mozart)
Jump up ^ Milada Jonášová : `` Eine Aufführung der g - moll - Sinfonie KV 550 bei Baron van Swieten im Beisein Mozarts '' , in : Mozart Studien 20 , Tutzing
2011 , pp. 253 -- 268 . An abridged English translation was published in the Newsletter of the Mozart Society of America 16.1 ( 2012 ) , currently available on
line at ( 2 ) . The letter reads `` im Wien habe ich selbst es von verstorbenem Mozart gehört , als Er sie bei Baron Wanswiten ( sic ) hat produciren lassen ,
das ( s ) er wärend der production aus dem Zimmer sich hat entfernen müssen , wie man Sie unrichtig aufgeführt hat '' , meaning `` and in Vienna I have heard
myself from the departed Mozart , that when he had it performed in Baron Wanswiten 's rooms , he had to leave the room during the performance because it was
being played so incorrectly '' . Jump up ^ List from Zaslaw 1983 .
</item 15>

<item 16>
Symphony No. 40 (Mozart)
The contrapuntal opening bars of this movement appear thus in keyboard reduction : The minuet begins with an angry , cross-accented hemiola rhythm and a pair of
three - bar phrases , as shown in the following piano reduction : Various commentators have asserted that while the music is labelled `` minuet '' , it would
hardly be suitable for dancing . The contrasting gentle trio section , in G major , alternates the playing of the string section with that of the winds . The
fourth movement opens with a series of rapidly ascending notes outlining the tonic triad illustrating what is commonly referred to as the Mannheim rocket . The
movement is written largely in eight - bar phrases , following the general tendency toward rhythmic squareness in the finales of classical - era symphonies . A
remarkable modulating passage in which every tone in the chromatic scale but one is played , strongly destabilising the key , occurs at the beginning of the
development section . The single note left out is in fact a G ( the tonic ) . The symphony typically has a duration of about 25 minutes . Reception ( edit )
This work has elicited varying interpretations from critics .
</item 16>

<item 17>
Symphony No. 40 (Mozart)
Symphony No. 40 ( Mozart ) - wikipedia Symphony No. 40 ( Mozart ) Jump to : navigation , search Symphony No. 40 in G minor , KV. 550 was written by Wolfgang
Amadeus Mozart in 1788 . It is sometimes referred to as the `` Great G minor symphony '' , to distinguish it from the `` Little G minor symphony '' , No. 25 .
The two are the only extant minor key symphonies Mozart wrote . Contents ( hide ) 1 Composition 2 Premiere 3 The music 4 Reception 5 Influence 6 First recording
7 Media 8 Notes 9 References 10 External links Composition ( edit ) The date of completion of this symphony is known exactly , since Mozart in his mature years
kept a full catalog of his completed works ; he entered the 40th Symphony into it on 25 July 1788 . Work on the symphony occupied an exceptionally productive
period of just a few weeks during which time he also completed the 39th and 41st symphonies ( 26 June and 10 August , respectively ) .
</item 17>

<item 18>
Symphony No. 40 (Mozart)
Franz Schubert likewise copied down the music of Mozart 's minuet , and the minuet of his Fifth Symphony strongly evokes Mozart 's . Zaslaw has suggested that a
passage late in Joseph Haydn 's oratorio The Seasons ( 1801 ) , a meditation on death , quotes the second movement of the 40th Symphony and was included by
Haydn as a memorial to his long - dead friend . First recording ( edit ) The first known recording of the 40th Symphony is by the Victor Recording Company and
issued in 1915 under the title `` Symphony in G Minor '' . The Victor Concert Orchestra performed under the direction of conductor Walter B. Rogers . Media (
edit ) The following files contain a digital recording of a performance of the 40th Symphony by the Fulda Symphonic Orchestra . The performance took place on
March 18 , 2001 in the Orangerie in Fulda , Germany . 1st movement Molto allegro 2nd movement Andante 3rd movement Menuetto , Allegretto - Trio 4th movement
Allegro assai Problems playing these files ? See media help .
</item 18>

<item 19>
Symphony No. 40 (Mozart)
Reception ( edit ) This work has elicited varying interpretations from critics . Robert Schumann regarded it as possessing `` Grecian lightness and grace '' .
Donald Francis Tovey saw in it the character of opera buffa . Almost certainly , however , the most common perception today is that the symphony is tragic in
tone and intensely emotional ; for example , Charles Rosen ( in The Classical Style ) has called the symphony `` a work of passion , violence , and grief '' .
Although interpretations differ , the symphony is unquestionably one of Mozart 's most greatly admired works , and it is frequently performed and recorded .
Influence ( edit ) Ludwig van Beethoven knew the symphony well , copying out 29 bars from the score in one of his sketchbooks . As Gustav Nottebohm observed in
1887 , the copied bars appear amid the sketches for Beethoven 's Fifth Symphony , whose third movement begins with a pitch sequence similar to that of Mozart 's
finale ( see example above ) .
</item 19>

<item 20>
Symphony No. 40 (Mozart)
Zaslaw , Neal , and William Cowdery ( 1990 ) . The Compleat Mozart : A Guide to the Musical Works of Wolfgang Amadeus Mozart . New York : W.W. Norton & Company
. Extracts cited are viewable online at Google Books : ( 6 ) . External links ( edit ) Wikimedia Commons has media related to Symphony No. 40 ( Mozart ) .
Versions of the score : Sinfonie in g minor K. 550 ( 1st version ) : Score and critical report ( in German ) in the Neue Mozart - Ausgabe Sinfonie in g minor K.
550 ( 2nd version ) : Score in the Neue Mozart - Ausgabe Symphony No. 40 : Scores at the International Music Score Library Project ( IMSLP ) Kalmus miniature
editions , from the William and Gayle Cook Music Library at the Indiana University Jacobs School of Music A Public Domain version by the Columbia University
Orchestra at TEOC Classical Music Radio : Symphony No.
</item 20>
=== END ITEM id=189ace74d3d10384 ===

=== ITEM id=5e700ef025b54d8c ===
Gold sentences and facts:
Sentence 0:  The documentary explores the history of the mile and a half long stretch of road through West Hollywood known as Sunset Strip.
  Fact 0.0: The documentary explores the history of Sunset Strip.
  Fact 0.1: Sunset Strip is a mile and a half long stretch of road.
  Fact 0.2: Sunset Strip runs through West Hollywood.
Sentence 1:  The film features some early pioneers of the hardcore punk music scene including Bad Brains, Black Flag, D.O.A., Minor Threat, Minutemen, SSD, and others.
  Fact 1.0: The film features some early pioneers of the hardcore punk music scene.
  Fact 1.1: Bad Brains is an early hardcore punk pioneer featured in the film.
  Fact 1.2: Black Flag is an early hardcore punk pioneer featured in the film.
  Fact 1.3: D.O.A. is an early hardcore punk pioneer featured in the film.
  Fact 1.4: Minor Threat is an early hardcore punk pioneer featured in the film.
  Fact 1.5: Minutemen is an early hardcore punk pioneer featured in the film.
  Fact 1.6: SSD is an early hardcore punk pioneer featured in the film.
  Fact 1.7: The film features other early hardcore punk pioneers besides those named.

Retrieved items:
<item 1>
Punk's Not Dead (2007 film)
Punk's Not Dead is a 2007 documentary film directed by Susan Dynner, an American hardcore punk fan.

 The film claims to infiltrate American clubs, malls, recording studios, etc. where it sets out to claim hardcore punk and pop punk music is "thriving" from an
American perspective.

 Its content features performances largely from 1980s hardcore bands and MTV skate punk and pop punk/rock acts.

 It also includes various interviews and behind-the-scenes footage with the bands, labels and fans.
</item 1>

<item 2>
Hellfest (American music festival)
Hellfest was an American hardcore punk festival.

 Named for the intense summer heat at the show, the festival originally began featuring hardcore bands before crossing into several genres later on.

 Hellfest was known for its fan-friendly atmosphere, (including a lack of barriers, providing easy access to the stage for stage diving) and for its high
social-awareness, focusing on such causes as animal rights, with many attendees following the straight edge and/or vegan lifestyle.

 It continued as an annual event until it was cancelled in 2005.

 After its cancellation less than thirty-six hours before doors were scheduled to open on the festival's ninth year, some fans, unhappy with the inadequate
processing of refunds, filed small claims court lawsuits against promoter Keith Allen.
</item 2>

<item 3>
American Hardcore (film)
American Hardcore: The History of American Punk Rock 1980-1986 is a documentary directed by Paul Rachman and written by Steven Blush.

 It is based on the book "" also written by Blush.

 It was released on September 22, 2006 on a limited basis.

 The film features some early pioneers of the hardcore punk music scene including Bad Brains, Black Flag, D.O.A., Minor Threat, Minutemen, SSD, and others.

 It was released on DVD by Sony Pictures Home Entertainment on February 20, 2007.
</item 3>

<item 4>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 4>

<item 5>
Midnite Movies
Midnite Movies is a line of B movies released first on VHS and later on DVD by MGM Home Entertainment.

 The line was begun by MGM in March 2001 following its acquisition of Orion Pictures, which bought out Filmways, the owner of American International Pictures.

 AIP had a library of B movies from the 1950s and 1960s that were science fiction, horror, and exploitation films.

 The "Midnite Movies" collection is primarily derived from the AIP library (including most of Roger Corman's and Vincent Price's horror movies) but also
included Hammer Film Productions, Amicus Productions, United Artists, and Empire International Pictures movies as well.

 The DVDs were first released as single films but most later releases would be double features on single double-sided discs.

 Sony Pictures Home Entertainment later became owners of the MGM library and continued the "Midnite Movies" line with distributor 20th Century Fox Home
Entertainment.

 All double feature titles released on the 20th Century Fox label were two-disc packages.

 By 2011, no new titles were forthcoming; the previous catalog titles slowly went out of print and the "Midnite Movies" website was taken down.
</item 5>

<item 6>
Mayor of the Sunset Strip
Mayor of the Sunset Strip is a 2003 documentary film on the life of Rodney Bingenheimer directed by George Hickenlooper, and produced by Chris Carter.

 In 2011, Craig Hlavaty of the "Houston Press" named "Mayor of the Sunset Strip" at number eight on the paper's list of "The 31 Best Music Documentaries of All
Time".

 The film won the Best Documentary Feature at the 2004 Santa Barbara International Film Festival.
</item 6>

<item 7>
Riot on Sunset Strip
Riot on Sunset Strip is a 1967 counterculture-era exploitation movie, released by American International Pictures.

 It was filmed and released within four months of the late-1966 Sunset Strip curfew riots.
</item 7>

<item 8>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 8>

<item 9>
The Suicide File
The Suicide File was an American hardcore punk band from Boston, Massachusetts that formed in April 2001.

 The band wrote songs with a mostly political message, although many songs also dealt with social and personal problems.

 Most of the band's output was released on the Southern California-based hardcore label Indecision Records.

 The band reunited in June 2006 to embark on their first European Tour.

 Members of the bands are or have been affiliated with The Hope Conspiracy, Death By Stereo, When Tigers Fight, Adamantium, Give Up the Ghost/American
Nightmare, Clouds, Panic and many more.

 Most of these are bands with whom Alexander has drummed for short periods of time.

 Dave Weinberg was also known for his frequent collaborations and duets with Julie Ecker and James "Boom Boom" Auclair (cf. unpublished correspondence with the
artists).

 Despite their short tenure, The Suicide File continues to be revered within the hardcore punk community for their musical output and lasting impression on the
flourishing Boston hardcore scene.

 The band since 2006 has played a small number of successfully sized reunion sets.
</item 9>

<item 10>
Sunset Strip curfew riots
The Sunset Strip curfew riots, also known as the "hippie riots", were a series of early counterculture-era clashes that took place between police and young
people on the Sunset Strip in Hollywood, California, beginning in the mid-1966 and continuing on and off through the early 1970s.
</item 10>

<item 11>
Hardcore (1979 film)
Hardcore is a 1979 American crime drama film written and directed by Paul Schrader and starring George C. Scott, Peter Boyle and Season Hubley.

 The story concerns a father searching for his daughter, who has vanished only to appear in a pornographic film.

 Writer-director Schrader had previously written the screenplay for Martin Scorsese's "Taxi Driver", and both films share a theme of exploring an unseen
subculture.
</item 11>

<item 12>
Vito (film)
Vito is a 2011 documentary produced and directed by Jeffrey Schwarz of the Los Angeles-based production company Automat Pictures.

 The film documents the life of Vito Russo, gay activist, film scholar, and author of "The Celluloid Closet".
</item 12>

<item 13>
American Tragedy (album)
American Tragedy is the second studio album by American rap rock band Hollywood Undead.

 Production for the album began following the induction of Daniel Murillo into the band in early 2010 and lasted until December.

 Don Gilmore and Ben Grosse, who helped produce the band's debut album, "Swan Songs" (2008), also returned to produce the album along with several other
producers including Kevin Rudolf, Sam Hollander, Dave Katz, Griffin Boice, Jeff Halavacs, and Jacob Kasher.

 The album is musically heavier and features darker lyrical content than the band's previous effort.

 Originally set to release in March, "American Tragedy" was released on April 5, 2011 in the United States and was released on various other dates that month in
other countries.

 A remix of the album, "American Tragedy Redux", was released on November 21, 2011.
</item 13>

<item 14>
Gasland
Gasland is a 2010 American documentary written and directed by Josh Fox.

 Nominated for an Academy Award for Best Documentary in 2011, the film focuses on communities in the United States affected by natural gas drilling and,
specifically, a method of horizontal drilling into shale formations known as hydraulic fracturing.

 The film was a key mobilizer for the anti-fracking movement, and "brought the term 'hydraulic fracturing' into the nation's living rooms" according to "The New
York Times".

 The film was nominated for the Academy Award for Best Documentary Feature.
</item 14>

<item 15>
Life at the End of the Rainbow
Life at the End of the Rainbow is a 2002 documentary by Australian filmmaker Wayne Coles-Janess about the small farming community of Rainbow, population 500,
which lies on the edge of the Big Desert, North Western Victoria, Australia.

 It is 55 minutes long.
</item 15>

<item 16>
Sunset Strip
Sunset Strip is the mile-and-a-half (2.4 km) stretch of Sunset Boulevard that passes through West Hollywood, California.

 It extends from West Hollywood's eastern border with Hollywood at Crescent Heights Boulevard to its western border with Beverly Hills at Sierra Drive.

 Sunset Strip is probably the best-known portion of Sunset Boulevard, with boutiques, restaurants, rock clubs, and nightclubs.

 It is also known for its array of huge, colorful billboards.
</item 16>

<item 17>
Sunset Strip (2012 film)
Sunset Strip is a 2012 documentary directed by Hans Fjellestad, and produced by Tommy Alastra.

 The documentary explores the history of the mile and a half long stretch of road through West Hollywood known as Sunset Strip.
</item 17>

<item 18>
Dana Brown
Dana Brown (born December 11, 1959 in Dana Point, California) is an American surfer and filmmaker, and is the oldest son of filmmaker Bruce Brown.

 His films include "The Endless Summer Revisited" (2000) which is made up of unused footage from "The Endless Summer" (1964) and "The Endless Summer II" (1994),
as well as some original interviews with the stars of those films.

 His first all-original film was "Step Into Liquid" (2003) followed by a documentary on the Baja 1000 titled "Dust to Glory" (2005).

 In 2009, he debuted a new film called "Highwater" during the 100th anniversary of the Santa Monica Pier; the film follows life on the North Shore and the
surfers who compete in the Vans Triple Crown of Surfing.

 In 2014, the movie "On Any Sunday, The Next Chapter" continues the saga of motocross documentaries which began with the 1972 Academy Award for Documentary
Feature nominated film "On Any Sunday" (1971).
</item 18>

<item 19>
All Ages: The Boston Hardcore Film
All Ages: The Boston Hardcore Film, a Gallery East Production in association with Stone Films/NYC, is a documentary directed by Drew Stone, which had its world
premier at the Independent Film Festival of Boston on April 27, 2012.

 The film features interviews, archival footage and the music of Boston’s early hardcore bands including Deep Wound, DYS, Gang Green, Impact Unit, Jerry's Kids,
Negative FX, SS Decontrol, The Freeze and The F.U.'s.

 Also featured in the film are interviews with renowned author Michael Patrick MacDonald ("Easter Rising", "All Souls"), Actress Christine Elise McCarthy,
Advertising Executive Jonathan Anastas, Thrasher Magazine Editor Jake Phelps, "American Hardcore" Director Paul Rachman, and Newbury Comics owner Michael
Dreese.

 "All Ages" has been released on DVD with numerous extras and director's commentary.
</item 19>

<item 20>
I Against I
I Against I is the third studio album by the American hardcore punk band Bad Brains.

 It was released in November 1986 through SST Records with the catalog number SST 065.

 The best-selling album in the band's catalog, "I Against I" is a critically acclaimed album that mixes American hardcore punk with funk, soul, reggae and heavy
metal.

 It is also included in the book "1001 Albums You Must Hear Before You Die".

 The album featured an MTV video for the title track directed by Paul Rachman who later went on to direct the documentary feature film "American Hardcore".
</item 20>
=== END ITEM id=5e700ef025b54d8c ===

=== ITEM id=7f7ad082eda55e3b ===
Gold sentences and facts:
Sentence 0: Cherie Ann Currie (born November 30, 1959) is an American musician (instrumentalist, singer, songwriter), actress and artist.
  Fact 0.0: Cherie Ann Currie was born November 30, 1959.
  Fact 0.1: Cherie Ann Currie is an American musician.
  Fact 0.2: Cherie Ann Currie is an instrumentalist, singer, and songwriter.
  Fact 0.3: Cherie Ann Currie is an actress.
  Fact 0.4: Cherie Ann Currie is an artist.
Sentence 1: Steve Augeri (born January 30, 1959) is an American rock singer best known for his work with Tall Stories, Tyketto, and Journey.
  Fact 1.0: Steve Augeri was born January 30, 1959.
  Fact 1.1: Steve Augeri is an American rock singer.
  Fact 1.2: Steve Augeri is best known for his work with Tall Stories.
  Fact 1.3: Steve Augeri is best known for his work with Tyketto.
  Fact 1.4: Steve Augeri is best known for his work with Journey.

Retrieved items:
<item 1>
Berlin (band)
Berlin is an American new wave band.

 The group was formed in Orange County in 1979 by John Crawford (bass guitar).

 Band members included Crawford, Terri Nunn (vocals), David Diamond (keyboards), Ric Olsen (guitar), Matt Reid (keyboards) and Rod Learned (drums).

 The band gained mainstream-commercial success in the early 1980s with singles including "The Metro", "Sex (I'm A..

.)

", "No More Words" and then in the mid 1980s with the chart-topping single "Take My Breath Away" from the 1986 film "Top Gun".
</item 1>

<item 2>
Cherushii
Cherushii (Chelsea Faith Dolan) (September 14, 1983 – December 2, 2016) was an American electronic music producer, DJ, live performer, and radio host based in
San Francisco.

 Influenced by house music, Detroit techno, and disco, she released several recordings on the independent dance music label 100% Silk, including "Queen of
Cups", "Far Away So Close", and "Memory of Water", reissued in 2017.

 KQED named Cherushii's album "Meow Wolf’s Arcade Soundtracks: Wiggy’s Plasma Plex" one of the 10 best bay area albums of 2016.

 While Cherushii has received little recognition from mainstream media, her music is of enormous influence in the underground music scene.

 Fellow electronic musician Maria Minerva has called Cherushii criminally underrated.
</item 2>

<item 3>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 3>

<item 4>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 4>

<item 5>
Cherie Currie
Cherie Ann Currie (born November 30, 1959) is an American musician (instrumentalist, singer, songwriter), actress and artist.

 Currie was the lead vocalist of the Runaways, a rock band from Los Angeles, in the mid-to-late 1970s.

 After the Runaways, she became a solo artist.

 Then she teamed up with her identical twin sister, Marie Currie, and released an album with her.

 They released a duet "Since You Been Gone" which charted number 95 on US charts.

 Their band was called Cherie and Marie Currie.

 She is also well known for her role in the movie "Foxes".
</item 5>

<item 6>
Messin' with the Boys
Messin' with the Boys is the second post-Runaways album by Cherie Currie, released in 1980 For this album Currie worked with her identical twin sister, Marie
Currie.

 Their band was called "Cherie and Marie Currie".

 Marie was a guest vocalist on Cherie's first album, so Marie went on tour with Cherie to support her first album, "Beauty's Only Skin Deep".

 When Marie would join Cherie on stage to sing the encores the audience would go wild.

 So Cherie ran with the idea of two blonds are better than one.

 The idea paid off because "Messin' with the Boys" received more radio play than "Beauty's Only Skin Deep", and their song "Since You Been Gone" made it to 95
on US charts.

 The single "This Time" and the album Messin' with the Boys made the top 200 on U.S. charts.

 This makes Messin' with the Boys Cherie Currie's most successful album.

 "I Just Love the Feeling" originally surfaced on the 1974 album, "S.S.
</item 6>

<item 7>
Clearview 77
Clearview 77 was a punk rock quartet hailing from Brooklyn, NY.

 Born in the summer of 1996, CV77 was the true definition of the "local" band.

 The band has played countless shows within the East Coast with acts like Face to Face, New Found Glory, Finch, Saves the Day, The Amazing Crowns, US Bombs, Big
Wig, Murphy's Law, Alkaline Trio, The Queers, GOB, and many more.

 In their 8-year existence the band managed to finish at the top of the charts and competitions for CMJ, Discmakers, Garageband.com, mp3.com, Jim Beam,
Loudenergy, had a song aired on CNN and Good Morning America, and added to college radio stations across the US.

 The band also finished in the top 10 in 92.3 FM K-ROCK' best unsigned band of 2000 contest.

 Clearview 77 have also been featured on multiple compilations with acts like NOFX, New Found Glory, Auto Pilot Off, Agnostic Front, Midtown, ALL, Saves the
Day, Down By Law, Circle Jerks, and many more.
</item 7>

<item 8>
The Idols with Sid Vicious
The Idols with Sid Vicious is a concert album of former Sex Pistols bassist Sid Vicious performing with The Idols; though recorded in September 1978, it wasn't
released until 1993.

 Steve Dior provided a recording of this performance to the New Rose record label.

 It was originally released by the Fan Club division of New Rose.

 It was also released in Japan by Teichiku Records, under license from New Rose.
</item 8>

<item 9>
Steve Augeri
Steve Augeri (born January 30, 1959) is an American rock singer best known for his work with Tall Stories, Tyketto, and Journey.
</item 9>

<item 10>
Marie Currie
Marie Michelle Currie (born November 30, 1959) is an American singer, songwriter, actress, and artist.

 Currie is best known for playing in a band with her identical twin Cherie Currie called Cherie & Marie Currie.

 Their song "Since You Been Gone" charted at number 95 on the US charts.

 Marie played Singing Maid Marie in "The Rosebud Beach Hotel" and is now a popular multi-media sculptress and artist.
</item 10>

<item 11>
Terri Nunn
Terri Kathleen Nunn (born June 26, 1961), is an American singer and actress.

 She is best known as the lead vocalist of the new wave/synthpop band Berlin.
</item 11>

<item 12>
Cher filmography
Throughout her acting career, Cher has mainly in comedy, drama, and romance films.

 She has appeared in thirteen films, including two as a cameo.

 She has also appeared in one starring theater role, numerous television commercials and directed a piece of the motion picture "If These Walls Could Talk" in
1996 and some of her music videos of the Geffen-era in late 1980s and in early 1990s.

 Cher has starred in various international television commercials, as well as high-profile print advertising for Lori Davis (1992).

 Before she started her film career, she had a couple of hits in the 1960s, as a solo artist, and with her ex-husband Sonny Bono as the couple Sonny & Cher.
</item 12>

<item 13>
Age of Chance
Age of Chance were a British alternative rock-dance crossover band from Leeds, England active from 1985 to 1991.

 They were perhaps most known for their mutant metallic cover of Prince's "Kiss" which topped the UK Indie Chart in 1986, and peaked at No. 50 in the UK Singles
Chart in January the following year.

 Despite signing for major label Virgin, and being favourites with the UK music press, they never enjoyed a major hit in the UK, although "Don't Get Mad… Get
Even" reached No. 8 on the US "Billboard" Hot Dance/Club Play chart.
</item 13>

<item 14>
Young and Wild (album)
Young and Wild is a compilation by Cherie & Marie Currie.

 This album has all 10 original tracks from Messin' with the Boys, six songs from Beauty's Only Skin Deep, three songs Cherie Currie sang with The Runaways, and
one new track co-written by Marie Currie, "Longer Than Forever".

 "Longer Than Forever" was the B side of the single "Since You Been Gone".
</item 14>

<item 15>
Reverie (Cherie Currie album)
Reverie is the third full-length studio album by Cherie Currie.

 Released on iTunes March 16, 2015.

 Cherie released the CD version of this album June 5, 2015 on her eBay page cheriecurriedirect.

 There is a 35-year gap between Cherie's last full-length studio album, 1980's Messin' with the Boys (with Marie Currie), and 2015's Reverie.

 This is last studio album Kim Fowley produced before his death.

 Kim helped Cherie release this album to make amends with her after all the money he swindled her out of when she was in the Runaways and for releasing her and
Marie's music on Young and Wild without their approval.

 After Kim's death Cherie's son, Jake Hays, took over producing.
</item 15>

<item 16>
Blitz Kids
The Blitz Kids were a group of young people who frequented the weekly Blitz club-night in Covent Garden, London in 1979-80, and are credited with launching the
New Romantic subcultural movement.

 It was Andrew Czezowski (Ex manager of The Damned) and Susan Carrington who went on to start The Roxy club with Barry Jones that introduced Steve Strange and
Rusty Egan to the Blitz in Covent Garden, which started the New Romantic Movement.

 Among the many attendees were Rusty Egan, Steve Strange, Boy George, Marilyn, Alice Temple, Perri Lister, Princess Julia, Philip Sallon, Carl Teper and Martin
Degville (later to be the frontman of Tony James' Sigue Sigue Sputnik).

 Crucially, the club lay between two art colleges (St Martin's School and Central School) and became a testbed for student fashion designers who set London
ablaze during the 1980s.
</item 16>

<item 17>
Richie Furay
Paul Richard "Richie" Furay (born May 9, 1944) is an American singer, songwriter, and Rock & Roll Hall of Fame member who is best known for forming the bands
Buffalo Springfield with Stephen Stills, Neil Young, Bruce Palmer, and Dewey Martin, and Poco with Jim Messina, Rusty Young, George Grantham and Randy Meisner.

 His best known song (originally written during his tenure in Buffalo Springfield, but eventually performed by Poco, as well) was "Kind Woman", which he wrote
for his wife, Nancy.
</item 17>

<item 18>
The Runaways (film)
The Runaways is a 2010 American drama film about the 1970s rock band of the same name written and directed by Floria Sigismondi.

 It is based on the book "Neon Angel: A Memoir of a Runaway" by the band's original lead vocalist Cherie Currie.

 The film stars Dakota Fanning as Currie, Kristen Stewart as rhythm guitarist and vocalist Joan Jett, and Michael Shannon as record producer Kim Fowley.

 "The Runaways" depicts the formation of the band in 1975 and focuses on the relationship between Currie and Jett until Currie's departure from the band.

 The film grossed about $4.7 million worldwide and received generally favorable reviews from critics.
</item 18>

<item 19>
Rock Star Supernova
Rock Star Supernova was a reality television-formed supergroup consisting of drummer Tommy Lee (Mötley Crüe), bassist Jason Newsted (ex-Metallica), guitarist
Gilby Clarke (ex-Guns N' Roses) and singer Lukas Rossi.

 The band was formed during the second season of the Rock Star Reality TV series which was called .
</item 19>

<item 20>
Where Do You Go (Cher song)
"Where Do You Go" is a song written by Sonny Bono.

 It was released as the first single by Cher in the later quarter of 1965 for her second album "The Sonny Side of Cher".

 It fell short of the "Billboard" Hot 100's top 20, but still earned Cher a moderate success, by reaching the Top 40.

 It was followed by the U.S. #2 smash hit "Bang Bang (My Baby Shot Me Down)" which saw a release early the following year.

 It was a bigger hit in Canada, where it reached #5 on the singles chart.
</item 20>
=== END ITEM id=7f7ad082eda55e3b ===
