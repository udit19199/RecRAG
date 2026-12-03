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

This file has 1 items.

=== ITEM id=d4cf1e591edbf23c ===
Gold sentences and facts:
Sentence 0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 0.0: The Nintendo Entertainment System, also abbreviated as NES, is an 8-bit home video game console.
  Fact 0.1: The Nintendo Entertainment System was developed and manufactured by Nintendo.
  Fact 0.2: The Nintendo Entertainment System was initially released in Japan as the Family Computer.
  Fact 0.3: The Family Computer is also known by the portmanteau abbreviation Famicom and abbreviated as FC.
  Fact 0.4: The Family Computer was released on July 15, 1983.
  Fact 0.5: The Nintendo Entertainment System was later released in North America during 1985.
  Fact 0.6: The Nintendo Entertainment System was released in Europe during 1986.
  Fact 0.7: The Nintendo Entertainment System was released in Australia in 1987.
  Fact 0.8: In South Korea the Nintendo Entertainment System was known as the Hyundai Comboy.
  Fact 0.9: The Hyundai Comboy was distributed by SK Hynix, which was then known as Hyundai Electronics.
  Fact 0.10: The Nintendo Entertainment System was succeeded by the Super Nintendo Entertainment System.
Sentence 1: During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However, competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most notable holdouts.
  Fact 1.0: During the NES era, Nintendo maintained exclusive control over titles released for the NES.
  Fact 1.1: Nintendo had to approve every NES game.
  Fact 1.2: Each third-party developer could release only up to five NES games per year.
  Fact 1.3: Some third parties got around the five-games-per-year limit by using different names.
  Fact 1.4: Konami used the 'Ultra Games' brand to get around the five-games-per-year limit.
  Fact 1.5: Games for the NES could not be released on another console within two years.
  Fact 1.6: Nintendo was the exclusive manufacturer and supplier of NES cartridges.
  Fact 1.7: Competition from Sega's console brought an end to this practice.
  Fact 1.8: In 1991, Acclaim began releasing games for both the NES and Sega's console.
  Fact 1.9: Most of Nintendo's other licensees followed Acclaim over the next several years.
  Fact 1.10: Capcom was one of the most notable holdouts.
  Fact 1.11: Capcom licensed some games to Sega instead of producing them directly.
  Fact 1.12: Square was one of the most notable holdouts.
Sentence 2: Knight Rider is a racing video game for the Nintendo Entertainment System that is very loosely based on the television show of the same name.
  Fact 2.0: Knight Rider is a racing video game for the Nintendo Entertainment System.
  Fact 2.1: Knight Rider is very loosely based on the television show of the same name.

Retrieved items:
<item 1>
New Super Mario Bros. Wii
New Super Mario Bros. Wii is a 2009 side - scrolling platform video game developed and published by Nintendo for the Wii. A sequel to New Super Mario Bros., the
game was released worldwide in November 2009, and in Japan the following month. A high - definition remastered port for the Nvidia Shield TV was released
exclusively in China in December 2017.
</item 1>

<item 2>
Christopher Knights
Christopher Knights is an English voice actor, film editor and camera operator best known for providing the voice of Private the Penguin in Madagascar. He
worked on several DreamWorks films Shrek, Shrek 2, Shrek the Third and Shrek 4 - D. He started his filming career at Amblimation studios and worked on We're
Back! A Dinosaur's Story and Balto. When he joined DreamWorks he not only started his editing career but also his acting career. He worked on the Shrek series
as an associate editor and voice of the Three Blind Mice and Thelonious, Lord Farquad's Henchman. He worked many times with another English cameraman and voice
actor, Simon J. Smith.
</item 2>

<item 3>
IPod
The games are in the form of .ipg files, which are actually .zip archives in disguise[citation needed]. When unzipped, they reveal executable files along with
common audio and image files, leading to the possibility of third party games. Apple has not publicly released a software development kit (SDK) for
iPod-specific development. Apps produced with the iPhone SDK are compatible only with the iOS on the iPod Touch and iPhone, which cannot run clickwheel-based
games.
</item 3>

<item 4>
Injured Engine
Injured Engine is a 1984 puzzle game released for the Commodore 64 by Imagic. The player must diagnose problems in a simulated automobile engine; the game aims
to teach how engines work and how engine parts related to each other. It was created by an auto mechanic and a graphic artist. Imagic demonstrated it at the
1984 Consumer Electronics Show. Imagic designed it as part of an educational series that includes "Microsurgeon".
</item 4>

<item 5>
World Series Baseball (video game)
Sega Sports' World Series Baseball, or simply World Series Baseball, is a sports game developed by BlueSky Software and published by Sega for the Genesis/Mega
Drive and Game Gear. It is the first game in the series and was originally released in 1994. A version for the Sega 32X, "World Series Baseball starring Deion
Sanders", would follow in 1995.
</item 5>

<item 6>
Electronic Super Joy
Electronic Super Joy is a platform video game created by Michael Todd. The game is available for Microsoft Windows, OS X, Linux, Nintendo Wii U, PlayStation 4
and Xbox One. A PlayStation Vita release was planned, but later cancelled. The developers have announced plans to publish it on iOS and Android.
</item 6>

<item 7>
NFL (video game)
NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
</item 7>

<item 8>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 8>

<item 9>
Anti-aircraft warfare
The allies' most advanced technologies were showcased by the anti-aircraft defence against the German V-1 cruise missiles (V stands for Vergeltungswaffe,
"retaliation weapon"). The 419th and 601st Antiaircraft Gun Battalions of the US Army were first allocated to the Folkestone-Dover coast to defend London, and
then moved to Belgium to become part of the "Antwerp X" project. With the liberation of Antwerp, the port city immediately became the highest priority target,
and received the largest number of V-1 and V-2 missiles of any city. The smallest tactical unit of the operation was a gun battery consisting of four 90 mm guns
firing shells equipped with a radio proximity fuse. Incoming targets were acquired and automatically tracked by SCR-584 radar, developed at the MIT Rad Lab.
Output from the gun-laying radar was fed to the M-9 director, an electronic analog computer developed at Bell Laboratories to calculate the lead and elevation
corrections for the guns. With the help of these three technologies, close to 90% of the V-1 missiles, on track to the defence zone around the port, were
destroyed.
</item 9>

<item 10>
Xbox 360
The Xbox 360's advantage over its competitors was due to the release of high profile titles from both first party and third party developers. The 2007 Game
Critics Awards honored the platform with 38 nominations and 12 wins – more than any other platform. By March 2008, the Xbox 360 had reached a software attach
rate of 7.5 games per console in the US; the rate was 7.0 in Europe, while its competitors were 3.8 (PS3) and 3.5 (Wii), according to Microsoft. At the 2008
Game Developers Conference, Microsoft announced that it expected over 1,000 games available for Xbox 360 by the end of the year. As well as enjoying exclusives
such as additions to the Halo franchise and Gears of War, the Xbox 360 has managed to gain a simultaneous release of titles that were initially planned to be
PS3 exclusives, including Devil May Cry, Ace Combat, Virtua Fighter, Grand Theft Auto IV, Final Fantasy XIII, Tekken 6, Metal Gear Solid : Rising, and L.A.
Noire.
</item 10>

<item 11>
Yoshi's Woolly World
Yoshi's Woolly World is a side-scrolling platformer video game developed by Good-Feel and published by Nintendo for the Wii U. The game is the seventh main
entry in the "Yoshi" series of games, the first home console title in the series since 1997's "Yoshi's Story," as well as the spiritual successor to 2010's
"Kirby's Epic Yarn." The game was released worldwide throughout 2015. A port for the Nintendo 3DS, known as Poochy & Yoshi's Woolly World, was released
worldwide in early 2017.
</item 11>

<item 12>
IPod
On June 11, 2006, the British tabloid The Mail on Sunday reported that iPods are mainly manufactured by workers who earn no more than US$50 per month and work
15-hour shifts. Apple investigated the case with independent auditors and found that, while some of the plant's labour practices met Apple's Code of Conduct,
others did not: employees worked over 60 hours a week for 35% of the time, and worked more than six consecutive days for 25% of the time.
</item 12>

<item 13>
Caliber .50
Caliber .50 is a 1989 scrolling shooter arcade game developed by SETA Corporation. A port of the game was released for the Sega Genesis in 1991.
</item 13>

<item 14>
Ant Nation
Ant Nation is a real time strategy video game from Konami for WiiWare and Nintendo DS. The WiiWare version was released on July 13, 2009 in North America and
the Nintendo DS version was released on September 8, 2009.
</item 14>

<item 15>
Super Genjin 2
, is a 1995 2D platform video game by Hudson Soft for Super Famicom. It is the sequel to "Super Bonk" in the "Bonk" series, and the only platform game in the
series never to be released outside Japan.
</item 15>

<item 16>
Dragon Knight 4
Dragon Knight 4 (ドラゴンナイト４) is an erotic role-playing video game developed by ELF Corporation and released only in Japan for several platforms between 1994 and
1997. In 1994, the game first became available for PC MS-DOS, NEC PC-9801 and X68000, with a censored version ported to the Super Nintendo Entertainment System
in 1996 and later to the PC-FX, PlayStation and Sega Saturn in 1997. It was also adapted into illustrated novels and an anime miniseries.
</item 16>

<item 17>
Poptropica
Poptropica is an online role-playing game, developed in 2007 by Pearson Education's Family Education Network, and targeted towards children aged 6 to 15.
"Poptropica" was primarily the creation of Jeff Kinney, the author of the "Diary of a Wimpy Kid" series. As of 2015, he remains at the company as the Creative
Director.
</item 17>

<item 18>
Nintendo Entertainment System
Nintendo's near monopoly on the home video game market left it with a degree of influence over the industry. Unlike Atari, which never actively courted
third-party developers (and even went to court in an attempt to force Activision to cease production of Atari 2600 games), Nintendo had anticipated and
encouraged the involvement of third-party software developers; strictly, however, on Nintendo's terms. Some of the Nintendo platform-control measures were
adopted by later console manufacturers such as Sega, Sony, and Microsoft, although not as stringent.
</item 18>

<item 19>
Broforce
Broforce is a side-scrolling run-and-gun platform video game developed by Free Lives and published by Devolver Digital. Development began in April 2012 as a
game jam entry and continued with developer and popular support, existing as an Early Access game. The game was released on 15 October 2015 for Microsoft
Windows and OS X, and Linux port followed two days later. A PlayStation 4 version was released on 1 March 2016 and a Nintendo Switch port was released on 6
September 2018.
</item 19>

<item 20>
National Car Test
The National Car Test (the NCT) was introduced in 2000, since when all cars four years and older must undergo an NCT. The NCT due date is calculated by
reference to the date of first registration of the car, with tests due every two years for cars younger than 10 years. Annual Testing was introduced in June
2011 and is now a legal requirement for vehicles that present for their 10th anniversary test and each subsequent test. Vehicles can be inspected up to 90 days
in advance of the anniversary of the registration date. The waiting lists have proven to be long, with the 'priority list' taking in excess of a month.
</item 20>

<item 21>
Star Trek: Birth of the Federation
Star Trek: Birth of the Federation (also known as Star Trek: The Next Generation: Birth of the Federation and Birth of the Federation) is a 4X turn-based
strategy video game developed by MicroProse and published by Hasbro Interactive. The game was initially released on May 25, 1999 for Windows personal computers.
</item 21>

<item 22>
Cinematronics
About 1987, Cinematronics was acquired by Tradewest and renamed the Leland Corporation and continued to make arcade and PC game software. Tradewest was bought
out by WMS in 1994 to become their console division.
</item 22>

<item 23>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 23>

<item 24>
Insanely Twisted Shadow Planet
Insanely Twisted Shadow Planet is a shooter puzzle video game developed by Shadow Planet Productions (Fuelcell Games/Gagne International) and published by
Microsoft Studios for Xbox 360 and Microsoft Windows. A self-published DRM-free version with soundtrack included was featured in the Humble Indie Bundle 13.
</item 24>

<item 25>
Little Samson
Little Samson, known in Japan as , is a 1992 action platformer video game developed by Takeru and published by Taito Corporation for the Nintendo Entertainment
System.
</item 25>

<item 26>
Raving Rabbids: Alive & Kicking
Raving Rabbids: Alive & Kicking, known as "Rabbids: Fuori di schermo" in Italy, is a party video game developed by Ubisoft Milan and published on November 3,
2011 in Australia, November 4, 2011 in Europe and November 8, 2011 in North America for the Xbox 360. This is the sixth game from the "Raving Rabbids" games
franchise and it is the first Rabbids game not released on a Nintendo platform. The game was exclusively developed for the Kinect and consists of mini-games
with up to 4 players.
</item 26>

<item 27>
Star Voyager
Star Voyager is an outer space shooter for the Nintendo Entertainment System. The gameplay is a first-person shooter from inside the cockpit of a spaceship. The
player navigates "sub spaces" of a larger "world map." Gameplay takes place between different subspaces.
</item 27>

<item 28>
IPod
Apple did not develop the iPod software entirely in-house, instead using PortalPlayer's reference platform based on two ARM cores. The platform had rudimentary
software running on a commercial microkernel embedded operating system. PortalPlayer had previously been working on an IBM-branded MP3 player with Bluetooth
headphones. Apple contracted another company, Pixo, to help design and implement the user interface under the direct supervision of Steve Jobs. As development
progressed, Apple continued to refine the software's look and feel. Starting with the iPod Mini, the Chicago font was replaced with Espy Sans. Later iPods
switched fonts again to Podium Sans—a font similar to Apple's corporate font, Myriad. iPods with color displays then adopted some Mac OS X themes like Aqua
progress bars, and brushed metal meant to evoke a combination lock. In 2007, Apple modified the iPod interface again with the introduction of the
sixth-generation iPod Classic and third-generation iPod Nano by changing the font to Helvetica and, in most cases, splitting the screen in half by displaying
the menus on the left and album artwork, photos, or videos on the right (whichever was appropriate for the selected item).
</item 28>

<item 29>
Xbox 360
Noire. In addition, Xbox 360 versions of cross-platform games were generally considered superior to their PS3 counterparts in 2006 and 2007, due in part to the
difficulties of programming for the PS3.
</item 29>

<item 30>
Drac's Night Out
Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo
Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
</item 30>

<item 31>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 31>

<item 32>
Warlocked
Warlocked is a real-time strategy video game developed by Bits Studios and published by Nintendo for the Game Boy Color. Critical reception towards the game was
positive, it received a score of 86% on review aggregation website GameRankings. IGN named the game as the Best Game Boy Strategy game of 2000, and would later
list the game as one they would like to see on a hypothetical Virtual Console platform for the Nintendo DSi, owing partially due to its real-time strategy
interface. A sequel to the game, titled "Wizards", was in development for the Game Boy Advance, but was cancelled due to the lack of a publisher.
</item 32>

<item 33>
Super Mario Bros. 2
Super Mario Bros. 2 is a platform game developed and published by Nintendo for the Nintendo Entertainment System. The game was first released in North America
in October 1988, and in PAL regions the following year. Super Mario Bros. 2 has been remade or re-released for several video game consoles.
</item 33>

<item 34>
Caesars Palace 2000
Caesars Palace 2000 is a gambling simulation video game developed by Runecraft and published by Interplay Entertainment. It was released in North America and
Europe in June 2000 for the PlayStation, Dreamcast and Microsoft Windows' PCs. It is named after the famous Caesars Palace luxury hotel and casino on the Las
Vegas Strip in Las Vegas, Nevada.
</item 34>

<item 35>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 35>

<item 36>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 36>

<item 37>
Packy and Marlon
Packy & Marlon is an educational platform video game developed by WaveQuest and published by Raya Systems for the Super Nintendo Entertainment System. It was
designed to improve self-care behavior in children with Diabetes mellitus type 1. The game achieved some success with treatment groups. It is a part of
educational video game series from Raya that includes "Captain Novolin", "" and "Bronkie the Bronchiasaurus".
</item 37>

<item 38>
Nintendo Entertainment System
Nintendo was not as restrictive as Sega, which did not permit third-party publishing until Mediagenic in late summer 1988. Nintendo's intention, however, was to
reserve a large part of NES game revenue for itself. Nintendo required that they be the sole manufacturer of all cartridges, and that the publisher had to pay
in full before the cartridges for that game be produced. Cartridges could not be returned to Nintendo, so publishers assumed all the risk. As a result, some
publishers lost more money due to distress sales of remaining inventory at the end of the NES era than they ever earned in profits from sales of the games.
Because Nintendo controlled the production of all cartridges, it was able to enforce strict rules on its third-party developers, which were required to sign a
contract by Nintendo that would obligate these parties to develop exclusively for the system, order at least 10,000 cartridges, and only make five games per
year. A 1988 shortage of DRAM and ROM chips also reportedly caused Nintendo to only permit 25% of publishers' requests for cartridges. This was an average
figure, with some publishers receiving much higher amounts and others almost none.
</item 38>

<item 39>
Plumbers Don't Wear Ties
Plumbers Don't Wear Ties is an adult-oriented "romantic comedy" graphic adventure game/dating sim developed and published by Kirin Entertainment for the 3DO
Interactive Multiplayer. Although the game did have a PC version, it had very limited distribution and was published by United Pixtures itself. The game stars
Edward J. Foster and Jeanne Basone as John and Jane, two people who are being pressured by their respective parents to go out and find a spouse. The player's
task is to get John and Jane together.
</item 39>

<item 40>
Sunman (video game)
Sunman is an unreleased action video game developed by EIM and planned to be published by Sunsoft for the Nintendo Entertainment System in 1992. Despite being
mostly complete, it was never commercially released.
</item 40>

<item 41>
IPod
Video games are playable on various versions of iPods. The original iPod had the game Brick (originally invented by Apple's co-founder Steve Wozniak) included
as an easter egg hidden feature; later firmware versions added it as a menu option. Later revisions of the iPod added three more games: Parachute, Solitaire,
and Music Quiz.
</item 41>

<item 42>
NBA Jam 2002
NBA Jam 2002 is a sports Game Boy Advance game made by Acclaim Entertainment as licensed basketball simulation for the 2002-2003 NBA season. It was the
follow-up to "NBA Jam 2001" and was the last game in the "NBA Jam" series to mention a year in its title.
</item 42>

<item 43>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 43>

<item 44>
Stunt Race FX
Stunt Race FX, known in Japan as , is a cartoon-style, 3D-racing video game developed by Nintendo EAD with the assistance of Argonaut Software and published by
Nintendo for the Super NES. It was the second game to use the 3D-centric Super FX powered GSU-1.
</item 44>

<item 45>
Traffic Department 2192
Traffic Department 2192 is a top down shooter game for IBM PC, developed by P-Squared Productions and released in 1994 by Safari Software and distributed by
Epic MegaGames. The full game contains three episodes (Alpha, Beta, Gamma), each with twenty missions, in which the player pilots a "hoverskid" about a war-torn
city to complete certain mission objectives. The game was released as freeware under the Creative Commons License CC BY-ND 3.0 in 2007.
</item 45>

<item 46>
Chris Klaus
Christopher W. Klaus (born 1973 in Sarasota, Florida) is an American technology entrepreneur. He was founder and CTO of Internet Security Systems (ISS), a
company which he started in the early 1990s, and then sold to IBM in 2006 for $1.3B. As of 2016, he is the CEO of Kaneva, a game company which he founded in
2004, and also the main financier for multiple business accelerators in the Atlanta area.
</item 46>

<item 47>
Yoshi's Story
Yoshi's Story is a side-scrolling platform game published and developed by Nintendo for the Nintendo 64. It was first released in Japan in December 1997, and
worldwide the following year. It was re-released on the Wii's Virtual Console service in 2007, and later for the Wii U's Virtual Console in 2016.
</item 47>

<item 48>
Bigfoot (video game)
Bigfoot is a racing video game released in July 1990 for the Nintendo Entertainment System. It was developed by Beam Software and published by Acclaim. The game
was advertised by the legendary monster truck of the same name in the cartoon segment of the 1990 television show, "Video Power", titled "The Power Team". The
show also often used sound effects for the actions of not only Bigfoot, but others as well.
</item 48>

<item 49>
Sega Genesis
The Sega Genesis, known as the Mega Drive in regions outside of North America, is a 16 - bit home video game console developed and sold by Sega. The Genesis was
Sega's third console and the successor to the Master System. Sega released the console as the Mega Drive in Japan in 1988, followed by North America as the
Genesis in 1989. In 1990, the console was distributed as the Mega Drive by Virgin Mastertronic in Europe, Ozisoft in Australasia, and Tectoy in Brazil. In South
Korea, the systems were distributed by Samsung as the Super Gam * Boy and later the Super Aladdin Boy.
</item 49>

<item 50>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 50>

<item 51>
Super Gem Fighter Mini Mix
Super Gem Fighter Mini Mix, released in Japan as , is a Japanese children's fighting video game released by Capcom in 1997 for the CPS II arcade system. It was
ported to the PlayStation (which retained the "Pocket Fighter" title for its American and European release), Sega Saturn, and WonderSwan (in Japan only), as
well as PlayStation 2 as a part of the "SFA"-themed compilation title, "Street Fighter Alpha Anthology".
</item 51>

<item 52>
Celeste (video game)
Noel Berry (Skytorn) and Matt Thorson (TowerFall) created a prototype of Celeste in four days during a game jam, now named Celeste Classic. The result was a
difficult platformer with 30 levels for the Pico-8 fantasy video game console designed for speedrunning and precision reflexes. Kill Screen noted that the game
was a departure from Thorson's TowerFall, and had more in common with the game mechanics of his older games and Super Mario Maker work. The developers also took
inspiration from difficult, Super Nintendo-era platformers. Berry and Thorson developed the game into a standalone release with over 200 rooms spread between
eight chapters. They livestreamed parts of their development process on Twitch. The game was also demoed at the 2016 PAX West Indie Megabooth. Celeste released
on Nintendo Switch, PlayStation 4, Xbox One, Windows, Linux and macOS on January 25, 2018. The original Pico-8 prototype is included in the game as an
unlockable minigame. The game will eventually receive a limited collector's edition.
</item 52>

<item 53>
Wario Land: Super Mario Land 3
Wario Land: Super Mario Land 3 is a platform game developed by Nintendo for the Game Boy in 1994. It is the first video game to feature Wario as both a playable
character and the main character, as well as the first appearance of Captain Syrup and her Brown Sugar Pirates, recurring villains in the "Wario Land" series.
</item 53>

<item 54>
Spry Fox
Spry Fox is a video game producing company headquartered in Seattle, United States, that was founded in 2010 by David Edery and Daniel Cook. The company
produced the games Triple Town, a freemium strategy puzzle game with city-building game elements for social networks and mobile devices; Steambirds, a strategy
flying game for mobile devices; Road Not Taken, a roguelike puzzle game; and co-created Realm of the Mad God with Wild Shadow Studios. When Wild Shadow Studios
was acquired by Kabam in June 2012, Spry Fox sold its stake in the game to Kabam as part of the deal.
</item 54>

<item 55>
Donkey Kong
The games of the first genre are mostly single - screen platform / action puzzle types, featuring Donkey Kong as the opponent in an industrial construction
setting. Donkey Kong first made his appearance in the 1981 arcade machine called Donkey Kong, in which he faced Mario, now Nintendo's flagship character. This
game was also the first appearance of Mario, pre-dating the well - known Super Mario Bros. by four years. In 1994, the series was revived as the Donkey Kong
Country series, featuring Donkey Kong and his clan as protagonists in their native jungle setting versus a variety of anthropomorphic enemies, usually against
the Kremlings, a clan of crocodiles, and their leader King K. Rool. These are side - scrolling platform games. Titles outside these two genres have included
rhythm games (Donkey Konga), racing games (Diddy Kong Racing), and edutainment (Donkey Kong Jr. Math).
</item 55>

<item 56>
Sonic the Hedgehog (1991 video game)
Sonic the Hedgehog is a platform video game developed by Sonic Team and published by Sega for the Sega Genesis console. The game was first released in North
America in June 1991, and in PAL regions and Japan the following month. The game features an anthropomorphic hedgehog named Sonic in a quest to defeat Doctor
Robotnik, a scientist who has imprisoned animals in robots and stolen the magical Chaos Emeralds. Sonic the Hedgehog's gameplay involves collecting rings as a
form of health and a simple control scheme, with jumping and attacking controlled by a single button.
</item 56>

<item 57>
Freeway Fighter
Freeway Fighter is a single-player roleplaying gamebook written by Ian Livingstone, illustrated by Kevin Bulmer and originally published in 1985 by Puffin
Books. It was later republished by Wizard Books in 2005. It forms part of Steve Jackson and Ian Livingstone's "Fighting Fantasy" series. It is the 13th in the
series in the original Puffin series () and 23rd in the modern Wizard series ().
</item 57>

<item 58>
Microsoft Dangerous Creatures
Microsoft Dangerous Creatures is a discontinued educational programme by Microsoft Home. It was designed for Windows 3.1 and first published in August 1994. It
was included in the "Microsoft Home bundle pack" along with 'Encarta', 'Works Multimedia', Money and 'Arcade & Best of Windows Entertainment Pack'.
</item 58>

<item 59>
Mickey's Safari in Letterland
Mickey's Safari in Letterland is a 1993 educational Nintendo Entertainment System video game starring the famous cartoon character Mickey Mouse. In this game,
Mickey must collect all of the letters of the alphabet for his museum by going to six different territories (including places inspired by the Yukon and the
Caribbean). There are three levels of difficulty.
</item 59>

<item 60>
Celeste (video game)
The game will eventually receive a limited collector's edition. Thorson stated that he plans to release a set of "farewell levels" for Celeste some time in
2019.
</item 60>

<item 61>
Knight Rider (video game)
Knight Rider is a racing video game for the Nintendo Entertainment System that is very loosely based on the television show of the same name.
</item 61>

<item 62>
Philips CD-i
Philips at first marketed CD-i as a family entertainment product, and avoided mentioning video games to not compete against game consoles. Early software
releases focused heavily on educational, music, and self-improvement titles, with only a few games, many of them adaptations of board games such as Connect
Four. However, the system was handily beaten in the market for multimedia devices by cheap low-end PCs, and the games were the best-selling software. By 1993
Philips encouraged MS-DOS and console developers to create games, introduced a $250 peripheral with more memory and support for full-motion video, and added to
new consoles a second controller port for multiplayer games.The attempts to develop a foothold in the games market were unsuccessful, as the system was designed
strictly as a multimedia player and thus was under-powered compared to other gaming platforms on the market in most respects. Earlier CD-i games included
entries in popular Nintendo franchises, although those games were not developed by Nintendo. Specifically, a Mario game (titled Hotel Mario), and three Legend
of Zelda games were released: Zelda: The Wand of Gamelon, Link: The Faces of Evil and Zelda's Adventure.
</item 62>

<item 63>
Ready Player One
Ready Player One is a 2011 LitRPG science fiction novel, and the debut novel of American author Ernest Cline. The story, set in a dystopian 2040s, follows
protagonist Wade Watts on his search for an Easter egg in a worldwide virtual reality game, the discovery of which will lead him to inherit the game creator's
fortune. Cline sold the rights to publish the novel in June 2010, in a bidding war to the Crown Publishing Group (a division of Random House). The book was
published on August 16, 2011. An audiobook was released the same day; it was narrated by Wil Wheaton, who was mentioned briefly in one of the chapters. In 2012,
the book received an Alex Award from the Young Adult Library Services Association division of the American Library Association and won the 2012 Prometheus
Award.
</item 63>

<item 64>
Kirby's Dream Land
Kirby's Dream Land is an action platform video game developed by HAL Laboratory and published by Nintendo for the Game Boy. Released in 1992, it is the first
video game in the "Kirby" series and the debut of Kirby. As the inaugural "Kirby" title it created many conventions that would appear in later games in the
series. However, Kirby's iconic copy ability would not appear until "Kirby's Adventure", released less than one year later.
</item 64>

<item 65>
Battle Clash
Battle Clash is a mecha-themed light gun shooting game produced by Nintendo and Intelligent Systems and released for the Super Nintendo Entertainment System in
1992. The game supports the Super Nintendo's light gun, the Super Scope. It was followed by "" during the following year.
</item 65>

<item 66>
Nintendo Entertainment System
The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was
initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom
(ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In
South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was
succeeded by the Super Nintendo Entertainment System.
</item 66>

<item 67>
Ricochet Lost Worlds
Ricochet Lost Worlds was developed by Reflexive Entertainment and is the sequel to "Ricochet Xtreme". It features several new bricks, power-ups and background
art. It also has the new "ring" feature, where you try to collect all the rings on each level. If you collect all five rings on every level, you become "Ring
Master" and get the trophy at the end of the game. It is possible to beat the game without getting every ring, but it is less challenging.
</item 67>

<item 68>
H.I.V.E. (series)
Higher Institute of Villainous Education (2006) The Overlord Protocol (2007) Escape Velocity (2008) Interception Point / Spook's Tale (2009) (World Book day
Special, only 60 pages long and accompanied with other book) Dreadnought (2009) Rogue (2010) Zero Hour (2012) Aftershock (2014) Deadlock (2015)
</item 68>

<item 69>
Kirby's Return to Dream Land
Kirby's Return to Dream Land, released in Europe and Australia as Kirby's Adventure Wii, is a "Kirby" video game and the twelfth platform installment of the
series, developed by HAL Laboratory, and published by Nintendo. While "Kirby's Epic Yarn" was released in 2010, "Kirby's Return to Dream Land" is the first
traditional "Kirby" platforming home console game since "", which was released in 2000 for the Nintendo 64. The title was released in North America on October
24, 2011, in Japan on October 27, 2011, in Europe on November 25, 2011, and in Australia on December 1, 2011.
</item 69>

<item 70>
Super Mario Bros. 3
Super Mario Bros. 3 is a platform video game developed and published by Nintendo for the Nintendo Entertainment System (NES). It was first released in Japan on
October 23, 1988, and later in North America on February 12, 1990. The game was developed by Nintendo Entertainment Analysis and Development, led by Shigeru
Miyamoto and Takashi Tezuka. Enhanced remakes were later released on the Super NES in 1993 and the Game Boy Advance in 2003. The game has been re-released as a
Virtual Console title for the Wii, Nintendo 3DS, and Wii U consoles.
</item 70>

<item 71>
Beach Head 2000
Beach Head 2000 is a first-person shooter game developed by Digital Fusion. It was originally released by WizardWorks for Microsoft Windows and MacSoft for Mac
OS as a "value-priced" release. A loose remake of the 1983 computer game "Beach Head", it shared a similar premise, as players defend a beach against attack
utilizing a variety of weapons. A version of the game was also produced for video arcades by Tsunami Visual Technologies, available in various motion simulation
cabinets and Digital Fusion continues to sell the Windows version as a download via its website.
</item 71>

<item 72>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 72>

<item 73>
McAfee
On January 4, 2006, the Securities and Exchange Commission filed suit against McAfee for overstating its 1998–2000 net revenue by US$622,000,000. Without
admitting any wrongdoing, McAfee simultaneously settled the complaint, and agreed to pay a $50 million penalty and rework its accounting practices. The fine was
for accounting fraud; known as channel stuffing that served to inflate their revenue to their investors.
</item 73>

<item 74>
Batman: Arkham
Set one year after the events of Arkham City, Arkham Knight sees Batman facing Scarecrow along with the mysterious Arkham Knight (and his militia), who have
seized control of Gotham in a plan to destroy Batman, both physically and mentally, as well as the city.
</item 74>

<item 75>
Die Hard Trilogy 2: Viva Las Vegas
Die Hard Trilogy 2: Viva Las Vegas is a video game developed by n-Space and published by Fox Interactive for Microsoft Windows and PlayStation in 2000. It is a
sequel to "Die Hard Trilogy", which was based on the "Die Hard" series of action movies. Like its predecessor, the game features three distinct genres; a
third-person shooter, a light gun game, and an action driving game. However, unlike "Die Hard Trilogy", which featured three separate storylines based on the
first three "Die Hard" films, "Die Hard Trilogy 2" features a single original storyline that alternates between the three genres throughout the levels.
</item 75>

<item 76>
Mega Man X Collection
Mega Man X Collection is a compilation of video games developed by Capcom. Released on January 10, 2006 exclusively in North America for the GameCube and
PlayStation 2 platforms, "Mega Man X Collection" contains the first six games in the "Mega Man X" series, which originated on the Super Nintendo Entertainment
System and made its way primarily onto various 32-bit consoles. All six games are action platformers in which the player traverses a series of stages and gains
the special weapons of defeated bosses.
</item 76>

<item 77>
Tetrisphere
Tetrisphere is a falling block puzzle video game for the Nintendo 64 (N64) console. Developed by Canadian company H2O Entertainment, a nearly complete version
of the game was originally slated for release on the Atari Jaguar in early 1995. After Nintendo obtained its publishing rights, "Tetrisphere" was reworked for
the N64 and released on the platform in North America on August 11, 1997, and the PAL regions in February 1998.
</item 77>

<item 78>
Robert J. Bach
Robert J. Bach (born December 31, 1961), commonly known as Robbie Bach, was the President of Entertainment & Devices Division at Microsoft. He led the division
that was responsible for the Xbox, Xbox 360, Zune, Games for Windows, Windows Phone and the Microsoft TV platform. After 22 years at Microsoft, Robbie announced
his retirement from Microsoft effective in the fall of 2010. Robbie now speaks to corporate, academic and civic groups across the country and in 2015 completed
his first book, Xbox Revisited: A Game Plan for Corporate and Civic Renewal.
</item 78>

<item 79>
Dracula Unleashed
Dracula Unleashed is a 1993 video game created by ICOM Simulations and published by Viacom New Media for the Sega CD, Apple Macintosh and DOS platforms.
</item 79>

<item 80>
Super Smash Bros.
The gameplay objective differs from that of traditional fighters by aiming to knock opponents off of the stage instead of depleting life bars. The original
Super Smash Bros., released in 1999 for the Nintendo 64, had a small budget and was originally a Japan - only release, but its domestic success led to a
worldwide release. The series achieved even greater success with the release of Super Smash Bros. Melee, which was released in 2001 for the GameCube and became
the best - selling game on that system. A third installment, Super Smash Bros. Brawl, was released in 2008 for the Wii. Although HAL Laboratory has been the
developer of the first two titles, the third game was developed through the collaboration of several companies. The fourth and fifth installments, Super Smash
Bros. for Nintendo 3DS and Wii U, were released in 2014 for the Nintendo 3DS and Wii U, respectively. The 3DS installment was the first series title to be
released on a handheld platform.
</item 80>

<item 81>
Chakan: The Forever Man
Chakan: The Forever Man is a Sega Mega Drive/Genesis and Game Gear video game published by Sega of America during December 8, 1992. The game featured an
uncommonly dark premise for the time of its release, which saw the home console market flooded with licensed platformers based on family-friendly media.
</item 81>

<item 82>
Nintendo La Rivista Ufficiale
Nintendo La Rivista Ufficiale, also known by the acronym NRU, was the Italian edition of Official Nintendo video game magazine, specializing in all Nintendo
video game consoles and handheld gaming platforms.
</item 82>

<item 83>
Heavy Rain
Heavy Rain is an interactive drama and action-adventure game developed by Quantic Dream and published by Sony Computer Entertainment, released for PlayStation 3
in February 2010. The game features four protagonists involved with the mystery of the Origami Killer, a serial murderer who uses extended periods of rainfall
to drown his victims. The player interacts with the game by performing actions highlighted on screen related to motions on the controller, and in some cases,
performing a series of quick time events. The player's decisions and actions during the game affect the narrative; the main characters can be killed, and
certain actions may lead to alternative scenes and endings.
</item 83>

<item 84>
Five Nights at Freddy's
The first Five Nights at Freddy's game was released via Desura on August 8, 2014. On August 20, 2014, after it was approved by the service's crowdsourcing
platform Greenlight, Five Nights at Freddy's was also released via Steam. The games that followed were released on November 10, 2014; March 2, 2015; July 23,
2015; October 7, 2016; and December 4, 2017, respectively. A spin - off of the series, FNaF World was announced on a Steam post by Cawthon in September 2015,
and was released in January 2017. Cawthon releases most pictorial teasers of his games to his website, ``Scott Games '', and releases teaser trailers on his
YouTube channel.
</item 84>

<item 85>
Batman: Arkham
The first game, Batman: Arkham Asylum (2009), focuses on Batman trying to prevent the Joker from destroying Gotham City after he takes control of Arkham Asylum,
and he is forced to contend with numerous other villains he has incarcerated along the way. The second game, Arkham City (2011), is set a year later, after
Professor Hugo Strange expands Arkham into a massive super-prison enclosing a dilapidated segment of Gotham City; Batman is incarcerated and must uncover the
secret behind Strange's sinister scheme, ``Protocol 10 '', while slowly dying from an illness inflicted by the Joker. The third game, Arkham Origins (2013),
serves as a prequel set five years before Arkham Asylum, in which a younger and less - refined Batman must deal with eight deadly assassins contracted to kill
him by crime lord Black Mask on Christmas Eve, while also encountering the Joker for the first time. The fourth installment, Batman: Arkham Knight (2015), is
Rocksteady's conclusion to the series.
</item 85>

<item 86>
Itanium
In 1989, HP determined that Reduced Instruction Set Computing (RISC) architectures were approaching a processing limit at one instruction per cycle. HP
researchers investigated a new architecture, later named Explicitly Parallel Instruction Computing (EPIC), that allows the processor to execute multiple
instructions in each clock cycle. EPIC implements a form of very long instruction word (VLIW) architecture, in which a single instruction word contains multiple
instructions. With EPIC, the compiler determines in advance which instructions can be executed at the same time, so the microprocessor simply executes the
instructions and does not need elaborate mechanisms to determine which instructions to execute in parallel.
</item 86>

<item 87>
Philips CD-i
Nintendo and Philips had established an agreement to co-develop a CD-ROM enhancement for the Super Nintendo Entertainment System due to licensing disagreements
with Nintendo's previous partner Sony (an agreement that produced a prototype console called the SNES-CD). While Philips and Nintendo never released such a
CD-ROM add-on, Philips was still contractually allowed to continue using Nintendo characters.
</item 87>

<item 88>
Super Nintendo Entertainment System
The Super Nintendo Entertainment System (officially abbreviated the Super NES[b] or SNES[c], and commonly shortened to Super Nintendo[d]) is a 16-bit home video
game console developed by Nintendo that was released in 1990 in Japan and South Korea, 1991 in North America, 1992 in Europe and Australasia (Oceania), and 1993
in South America. In Japan, the system is called the Super Famicom (Japanese: スーパーファミコン, Hepburn: Sūpā Famikon?, officially adopting the abbreviated name of its
predecessor, the Family Computer), or SFC for short. In South Korea, it is known as the Super Comboy (슈퍼 컴보이 Syupeo Keomboi) and was distributed by Hyundai
Electronics. Although each version is essentially the same, several forms of regional lockout prevent the different versions from being compatible with one
another. It was released in Brazil on September 2, 1992, by Playtronic.
</item 88>

<item 89>
Robodemons
Robodemons is an action video game with shooting elements that was released for the Nintendo Entertainment System by Color Dreams on December 20, 1989. Like all
Color Dreams games, Robodemons was not officially licensed by Nintendo.
</item 89>

<item 90>
Return to Castle Wolfenstein
The source code for "Return to Castle Wolfenstein" and "Enemy Territory" was released under the GNU General Public License (GPL) on August 12, 2010. The
"ioquake3" developers at icculus.org announced the start of respective engine projects soon after.
</item 90>

<item 91>
.700 Nitro Express
The .700 Nitro Express (17.8×89mmR) is a big game rifle cartridge made by Holland & Holland, London, England. It was developed in 1988 by Jim Bell and William
Feldstein and built by H&H. Feldstein had tried unsuccessfully to get H&H to build a .600 Nitro Express for him, but they had already ceased production.
However, when Bell and Feldstein produced the entirely new .700 Nitro Express cartridge, they were able to attract the interest of H&H, which was looking for a
new big-bore cartridge. After production began, the backlog of orders was so great that it continued to 2007 and H&H restarted the production of .600 Nitro
Express guns.
</item 91>

<item 92>
Too Human
Too Human is an action role-playing game developed by Canadian developer Silicon Knights and published by Microsoft Studios for the Xbox 360 in August 2008. The
game is notable for having remained in development hell for almost ten years, originally planned for release on the Sony PlayStation in 1999. Development later
went into the Nintendo GameCube in 2000, before eventually selling the rights to Microsoft in 2005 and becoming an Xbox 360 exclusive.
</item 92>

<item 93>
Groove Games
Groove Games was a Canadian developer and publisher of video game. Established in 2001, Groove Games had published more than 20 retail game titles on the PC,
Xbox, and PlayStation 2 platforms.
</item 93>

<item 94>
Star Trek
While the show initially enjoyed high ratings, the average rating of the show at the end of its first season dropped to 52nd out of 94 programs. Unhappy with
the show's ratings, NBC threatened to cancel the show during its second season. The show's fan base, led by Bjo Trimble, conducted an unprecedented letter -
writing campaign, petitioning the network to keep the show on the air. NBC renewed the show, but moved it from primetime to the ``Friday night death slot '',
and substantially reduced its budget. In protest Roddenberry resigned as producer and reduced his direct involvement in Star Trek, which led to Fred Freiberger
becoming producer for the show's third and final season. Despite another letter - writing campaign, NBC cancelled the series after three seasons and 79
episodes.
</item 94>

<item 95>
International Karate +
International Karate +, often abbreviated as IK+, is a karate fighting video game published in 1987 by System 3, originally for the Commodore 64, Amstrad CPC
and ZX Spectrum. It has since been ported to a number of other platforms. The Commodore 64 version was released in the U.S. under the title Chop N' Drop.
</item 95>

<item 96>
Orcs Must Die! 2
Orcs Must Die! 2 is a trap based action-tower defense video game that Robot Entertainment developed as the follow-up to the original "Orcs Must Die!", with
Microsoft Game Studios publishing the sequel for Microsoft Windows on July 30, 2012 in the United States. On April 2, 2012, Microsoft announced the development
of "Orcs Must Die! 2" at the Penny Arcade Expo in Boston (PAX East), with their emphasis on co-operative gameplay as the principal addition over the original.
</item 96>

<item 97>
Trio The Punch – Never Forget Me...
The game was re-released in 2007 as part of , a series which ported arcade games from the 1980s and 90s to the PlayStation 2. The mobile phone game company
G-mode acquired the rights to the game after Data East's bankruptcy, and a mobile phone version of the game has been released for the Vodafone EZweb network.
</item 97>

<item 98>
Dynamite Dan
Dynamite Dan is a platform game written by Rod Bowkett for the ZX Spectrum and published by Mirrorsoft in 1985. It was ported to the Amstrad CPC, Commodore 64,
and MSX.
</item 98>

<item 99>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 99>

<item 100>
WWE 2K18
WWE 2K18 is a professional wrestling video game developed in a collaboration between Yuke's and Visual Concepts and published by 2K Sports. It is the nineteenth
installment in the WWE game series (fifth under the WWE 2K banner), serving as the following from their previous game WWE 2K17 (released in 2016). It was
released worldwide for Microsoft Windows, PlayStation 4 and Xbox One on October 17, 2017, with the Nintendo Switch version on December 6, 2017. This release
marks the return to Nintendo Platforms since WWE '13, as the first title in the series to be released on that platform. WWE 2K18 is the first video game in the
series to only be on eighth generation hardware and also first in the series released on PC alongside its console counterparts.
</item 100>
=== END ITEM id=d4cf1e591edbf23c ===
