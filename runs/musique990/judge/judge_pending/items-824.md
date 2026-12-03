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

=== ITEM id=3faab326899e4aaa ===
Gold sentences and facts:
Sentence 0: During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However, competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most notable holdouts.
  Fact 0.0: During the NES era, Nintendo maintained exclusive control over titles released for the system.
  Fact 0.1: Nintendo had to approve every game released for the NES.
  Fact 0.2: Each third-party developer could only release up to five games per year for the NES.
  Fact 0.3: Some third parties got around the five-games-per-year limit by using different names.
  Fact 0.4: Konami used the 'Ultra Games' brand to get around the five-games-per-year limit.
  Fact 0.5: Games released for the NES could not be released on another console within two years.
  Fact 0.6: Nintendo was the exclusive manufacturer and supplier of NES cartridges.
  Fact 0.7: Competition from Sega's console brought an end to this practice.
  Fact 0.8: In 1991, Acclaim began releasing games for both Nintendo's and Sega's platforms.
  Fact 0.9: Most of Nintendo's other licensees followed Acclaim over the next several years.
  Fact 0.10: Capcom licensed some games to Sega instead of producing them directly.
  Fact 0.11: Capcom and Square were the most notable holdouts from releasing games for both platforms.
Sentence 1: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 1.0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console.
  Fact 1.1: The Nintendo Entertainment System was developed and manufactured by Nintendo.
  Fact 1.2: The Nintendo Entertainment System was initially released in Japan as the Family Computer on July 15, 1983.
  Fact 1.3: The Family Computer's Japanese name is ファミリーコンピュータ (Hepburn: Famirī Konpyūta).
  Fact 1.4: The Family Computer is also known by the portmanteau abbreviation Famicom (ファミコン, Famikon).
  Fact 1.5: The Family Computer is abbreviated as FC.
  Fact 1.6: The Nintendo Entertainment System was released in North America during 1985.
  Fact 1.7: The Nintendo Entertainment System was released in Europe during 1986.
  Fact 1.8: The Nintendo Entertainment System was released in Australia in 1987.
  Fact 1.9: In South Korea, the Nintendo Entertainment System was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi).
  Fact 1.10: In South Korea, the Hyundai Comboy was distributed by SK Hynix.
  Fact 1.11: SK Hynix was known as Hyundai Electronics at that time.
  Fact 1.12: The Nintendo Entertainment System was succeeded by the Super Nintendo Entertainment System.
Sentence 2: Robodemons is an action video game with shooting elements that was released for the Nintendo Entertainment System by Color Dreams on December 20, 1989. Like all Color Dreams games, Robodemons was not officially licensed by Nintendo.
  Fact 2.0: Robodemons is an action video game with shooting elements.
  Fact 2.1: Robodemons was released for the Nintendo Entertainment System by Color Dreams on December 20, 1989.
  Fact 2.2: Like all Color Dreams games, Robodemons was not officially licensed by Nintendo.

Retrieved items:
<item 1>
Microsoft Dangerous Creatures
Microsoft Dangerous Creatures is a discontinued educational programme by Microsoft Home. It was designed for Windows 3.1 and first published in August 1994. It
was included in the "Microsoft Home bundle pack" along with 'Encarta', 'Works Multimedia', Money and 'Arcade & Best of Windows Entertainment Pack'.
</item 1>

<item 2>
Super Gem Fighter Mini Mix
Super Gem Fighter Mini Mix, released in Japan as , is a Japanese children's fighting video game released by Capcom in 1997 for the CPS II arcade system. It was
ported to the PlayStation (which retained the "Pocket Fighter" title for its American and European release), Sega Saturn, and WonderSwan (in Japan only), as
well as PlayStation 2 as a part of the "SFA"-themed compilation title, "Street Fighter Alpha Anthology".
</item 2>

<item 3>
IPod
The games are in the form of .ipg files, which are actually .zip archives in disguise[citation needed]. When unzipped, they reveal executable files along with
common audio and image files, leading to the possibility of third party games. Apple has not publicly released a software development kit (SDK) for
iPod-specific development. Apps produced with the iPhone SDK are compatible only with the iOS on the iPod Touch and iPhone, which cannot run clickwheel-based
games.
</item 3>

<item 4>
Celeste (video game)
The game will eventually receive a limited collector's edition. Thorson stated that he plans to release a set of "farewell levels" for Celeste some time in
2019.
</item 4>

<item 5>
Robodemons
Robodemons is an action video game with shooting elements that was released for the Nintendo Entertainment System by Color Dreams on December 20, 1989. Like all
Color Dreams games, Robodemons was not officially licensed by Nintendo.
</item 5>

<item 6>
Trio The Punch – Never Forget Me...
The game was re-released in 2007 as part of , a series which ported arcade games from the 1980s and 90s to the PlayStation 2. The mobile phone game company
G-mode acquired the rights to the game after Data East's bankruptcy, and a mobile phone version of the game has been released for the Vodafone EZweb network.
</item 6>

<item 7>
PlayerUnknown's Battlegrounds
Following the Chinese publication deal for the Windows version, Tencent Games and PUBG Corporation additionally announced that they were planning on releasing
two mobile versions based on the game in the country. The first, PUBG: Exhilarating Battlefield, is an abridged version of the original game, and was developed
by Lightspeed & Quantum Studio, an internal division of Tencent Games. The second, PUBG: Army Attack, includes more arcade - style elements, including action
taking place on warships, and was developed by Tencent's Timi Studio. Both versions are free - to - play, and were released for Android and iOS devices on
February 9, 2018. The games had a combined total of 75 million pre-registrations, and ranked first and second on the Chinese iOS download charts at launch.
Following a soft launch in Canada, an English version of Exhilarating Battlefield known as PUBG Mobile, was released worldwide on March 19, 2018.
</item 7>

<item 8>
Heavy Rain
Heavy Rain is an interactive drama and action-adventure game developed by Quantic Dream and published by Sony Computer Entertainment, released for PlayStation 3
in February 2010. The game features four protagonists involved with the mystery of the Origami Killer, a serial murderer who uses extended periods of rainfall
to drown his victims. The player interacts with the game by performing actions highlighted on screen related to motions on the controller, and in some cases,
performing a series of quick time events. The player's decisions and actions during the game affect the narrative; the main characters can be killed, and
certain actions may lead to alternative scenes and endings.
</item 8>

<item 9>
Plumbers Don't Wear Ties
Plumbers Don't Wear Ties is an adult-oriented "romantic comedy" graphic adventure game/dating sim developed and published by Kirin Entertainment for the 3DO
Interactive Multiplayer. Although the game did have a PC version, it had very limited distribution and was published by United Pixtures itself. The game stars
Edward J. Foster and Jeanne Basone as John and Jane, two people who are being pressured by their respective parents to go out and find a spouse. The player's
task is to get John and Jane together.
</item 9>

<item 10>
Sunman (video game)
Sunman is an unreleased action video game developed by EIM and planned to be published by Sunsoft for the Nintendo Entertainment System in 1992. Despite being
mostly complete, it was never commercially released.
</item 10>

<item 11>
Pokémon Trading Card Game
The Pokémon Trading Card Game (ポケモンカードゲーム, Pokemon Kādo Gēmu, ``Pokémon Card Game ''), abbreviated to PTCG or Pokémon TCG, is a collectible card game, based on
the Pokémon video game series, first published in October 1996 by Media Factory in Japan. In the US, it was initially published by Wizards of the Coast;
Nintendo eventually took over publishing the card game alongside the video games in June 2003.
</item 11>

<item 12>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 12>

<item 13>
Nintendo Entertainment System
Nintendo was not as restrictive as Sega, which did not permit third-party publishing until Mediagenic in late summer 1988. Nintendo's intention, however, was to
reserve a large part of NES game revenue for itself. Nintendo required that they be the sole manufacturer of all cartridges, and that the publisher had to pay
in full before the cartridges for that game be produced. Cartridges could not be returned to Nintendo, so publishers assumed all the risk. As a result, some
publishers lost more money due to distress sales of remaining inventory at the end of the NES era than they ever earned in profits from sales of the games.
Because Nintendo controlled the production of all cartridges, it was able to enforce strict rules on its third-party developers, which were required to sign a
contract by Nintendo that would obligate these parties to develop exclusively for the system, order at least 10,000 cartridges, and only make five games per
year. A 1988 shortage of DRAM and ROM chips also reportedly caused Nintendo to only permit 25% of publishers' requests for cartridges. This was an average
figure, with some publishers receiving much higher amounts and others almost none.
</item 13>

<item 14>
Mega Man X Collection
Mega Man X Collection is a compilation of video games developed by Capcom. Released on January 10, 2006 exclusively in North America for the GameCube and
PlayStation 2 platforms, "Mega Man X Collection" contains the first six games in the "Mega Man X" series, which originated on the Super Nintendo Entertainment
System and made its way primarily onto various 32-bit consoles. All six games are action platformers in which the player traverses a series of stages and gains
the special weapons of defeated bosses.
</item 14>

<item 15>
Warlocked
Warlocked is a real-time strategy video game developed by Bits Studios and published by Nintendo for the Game Boy Color. Critical reception towards the game was
positive, it received a score of 86% on review aggregation website GameRankings. IGN named the game as the Best Game Boy Strategy game of 2000, and would later
list the game as one they would like to see on a hypothetical Virtual Console platform for the Nintendo DSi, owing partially due to its real-time strategy
interface. A sequel to the game, titled "Wizards", was in development for the Game Boy Advance, but was cancelled due to the lack of a publisher.
</item 15>

<item 16>
Robert J. Bach
Robert J. Bach (born December 31, 1961), commonly known as Robbie Bach, was the President of Entertainment & Devices Division at Microsoft. He led the division
that was responsible for the Xbox, Xbox 360, Zune, Games for Windows, Windows Phone and the Microsoft TV platform. After 22 years at Microsoft, Robbie announced
his retirement from Microsoft effective in the fall of 2010. Robbie now speaks to corporate, academic and civic groups across the country and in 2015 completed
his first book, Xbox Revisited: A Game Plan for Corporate and Civic Renewal.
</item 16>

<item 17>
Orcs Must Die! 2
Orcs Must Die! 2 is a trap based action-tower defense video game that Robot Entertainment developed as the follow-up to the original "Orcs Must Die!", with
Microsoft Game Studios publishing the sequel for Microsoft Windows on July 30, 2012 in the United States. On April 2, 2012, Microsoft announced the development
of "Orcs Must Die! 2" at the Penny Arcade Expo in Boston (PAX East), with their emphasis on co-operative gameplay as the principal addition over the original.
</item 17>

<item 18>
Caesars Palace 2000
Caesars Palace 2000 is a gambling simulation video game developed by Runecraft and published by Interplay Entertainment. It was released in North America and
Europe in June 2000 for the PlayStation, Dreamcast and Microsoft Windows' PCs. It is named after the famous Caesars Palace luxury hotel and casino on the Las
Vegas Strip in Las Vegas, Nevada.
</item 18>

<item 19>
Marvel Comics
Goodman increased the price and size of Marvel's November 1971 cover-dated comics from 15 cents for 36 pages total to 25 cents for 52 pages. DC followed suit,
but Marvel the following month dropped its comics to 20 cents for 36 pages, offering a lower-priced product with a higher distributor discount.
</item 19>

<item 20>
Poptropica
Poptropica is an online role-playing game, developed in 2007 by Pearson Education's Family Education Network, and targeted towards children aged 6 to 15.
"Poptropica" was primarily the creation of Jeff Kinney, the author of the "Diary of a Wimpy Kid" series. As of 2015, he remains at the company as the Creative
Director.
</item 20>

<item 21>
Bigfoot (video game)
Bigfoot is a racing video game released in July 1990 for the Nintendo Entertainment System. It was developed by Beam Software and published by Acclaim. The game
was advertised by the legendary monster truck of the same name in the cartoon segment of the 1990 television show, "Video Power", titled "The Power Team". The
show also often used sound effects for the actions of not only Bigfoot, but others as well.
</item 21>

<item 22>
Donkey Kong
The games of the first genre are mostly single - screen platform / action puzzle types, featuring Donkey Kong as the opponent in an industrial construction
setting. Donkey Kong first made his appearance in the 1981 arcade machine called Donkey Kong, in which he faced Mario, now Nintendo's flagship character. This
game was also the first appearance of Mario, pre-dating the well - known Super Mario Bros. by four years. In 1994, the series was revived as the Donkey Kong
Country series, featuring Donkey Kong and his clan as protagonists in their native jungle setting versus a variety of anthropomorphic enemies, usually against
the Kremlings, a clan of crocodiles, and their leader King K. Rool. These are side - scrolling platform games. Titles outside these two genres have included
rhythm games (Donkey Konga), racing games (Diddy Kong Racing), and edutainment (Donkey Kong Jr. Math).
</item 22>

<item 23>
DinoSquad
DinoSquad is an American animated television series that was produced by DiC Entertainment Corporation and aired on the KEWLopolis block on CBS from November 3,
2007 - September 12, 2009. Reruns of the show used to air in syndication as part of the Cookie Jar Kids Network block. The show ran on Cookie Jar Toons. This
show, along with "Sushi Pack", was one of the last series produced by DiC before the company was acquired by and folded into Cookie Jar. The show was about five
teenagers, each with the power to turn into a respective dinosaur. They use this power to fight the villainous Victor Veloci, who is intent on returning the
world to the age of dinosaurs by turning humans and animals into new mutant dinosaurs and accelerating global warming.
</item 23>

<item 24>
Broforce
Broforce is a side-scrolling run-and-gun platform video game developed by Free Lives and published by Devolver Digital. Development began in April 2012 as a
game jam entry and continued with developer and popular support, existing as an Early Access game. The game was released on 15 October 2015 for Microsoft
Windows and OS X, and Linux port followed two days later. A PlayStation 4 version was released on 1 March 2016 and a Nintendo Switch port was released on 6
September 2018.
</item 24>

<item 25>
Raving Rabbids: Alive & Kicking
Raving Rabbids: Alive & Kicking, known as "Rabbids: Fuori di schermo" in Italy, is a party video game developed by Ubisoft Milan and published on November 3,
2011 in Australia, November 4, 2011 in Europe and November 8, 2011 in North America for the Xbox 360. This is the sixth game from the "Raving Rabbids" games
franchise and it is the first Rabbids game not released on a Nintendo platform. The game was exclusively developed for the Kinect and consists of mini-games
with up to 4 players.
</item 25>

<item 26>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 26>

<item 27>
Star Trek: Birth of the Federation
Star Trek: Birth of the Federation (also known as Star Trek: The Next Generation: Birth of the Federation and Birth of the Federation) is a 4X turn-based
strategy video game developed by MicroProse and published by Hasbro Interactive. The game was initially released on May 25, 1999 for Windows personal computers.
</item 27>

<item 28>
Packy and Marlon
Packy & Marlon is an educational platform video game developed by WaveQuest and published by Raya Systems for the Super Nintendo Entertainment System. It was
designed to improve self-care behavior in children with Diabetes mellitus type 1. The game achieved some success with treatment groups. It is a part of
educational video game series from Raya that includes "Captain Novolin", "" and "Bronkie the Bronchiasaurus".
</item 28>

<item 29>
RPG Metanoia
RPG Metanoia is a 2010 Philippine 3D computer-animated adventure film produced by Ambient Media, Thaumatrope Animation and Star Cinema. It is the first full
length Philippine animated movie presented in 3D. It was an official entry at the 2010 Metro Manila Film Festival. It won the title for 3rd Best Picture, Best
Sound Recording and Best Original Theme Song, as well as the Quezon City's Special Citation given for being a Gender Sensitive Movie. The stereoscopy of the
film was made by Roadrunner Network, Inc.
</item 29>

<item 30>
IPod
Video games are playable on various versions of iPods. The original iPod had the game Brick (originally invented by Apple's co-founder Steve Wozniak) included
as an easter egg hidden feature; later firmware versions added it as a menu option. Later revisions of the iPod added three more games: Parachute, Solitaire,
and Music Quiz.
</item 30>

<item 31>
Star Voyager
Star Voyager is an outer space shooter for the Nintendo Entertainment System. The gameplay is a first-person shooter from inside the cockpit of a spaceship. The
player navigates "sub spaces" of a larger "world map." Gameplay takes place between different subspaces.
</item 31>

<item 32>
Knight Rider (video game)
Knight Rider is a racing video game for the Nintendo Entertainment System that is very loosely based on the television show of the same name.
</item 32>

<item 33>
Die Hard Trilogy 2: Viva Las Vegas
Die Hard Trilogy 2: Viva Las Vegas is a video game developed by n-Space and published by Fox Interactive for Microsoft Windows and PlayStation in 2000. It is a
sequel to "Die Hard Trilogy", which was based on the "Die Hard" series of action movies. Like its predecessor, the game features three distinct genres; a
third-person shooter, a light gun game, and an action driving game. However, unlike "Die Hard Trilogy", which featured three separate storylines based on the
first three "Die Hard" films, "Die Hard Trilogy 2" features a single original storyline that alternates between the three genres throughout the levels.
</item 33>

<item 34>
Ant Nation
Ant Nation is a real time strategy video game from Konami for WiiWare and Nintendo DS. The WiiWare version was released on July 13, 2009 in North America and
the Nintendo DS version was released on September 8, 2009.
</item 34>

<item 35>
Five Nights at Freddy's
The first Five Nights at Freddy's game was released via Desura on August 8, 2014. On August 20, 2014, after it was approved by the service's crowdsourcing
platform Greenlight, Five Nights at Freddy's was also released via Steam. The games that followed were released on November 10, 2014; March 2, 2015; July 23,
2015; and October 7, 2016, respectively. A spin - off of the series, FNaF World was announced on a Steam post by Cawthon in September 2015, and was released in
January 2017. Cawthon releases most pictorial teasers of his games to his website, ``Scott Games '', and releases teaser trailers on his YouTube channel.
</item 35>

<item 36>
Insanely Twisted Shadow Planet
Insanely Twisted Shadow Planet is a shooter puzzle video game developed by Shadow Planet Productions (Fuelcell Games/Gagne International) and published by
Microsoft Studios for Xbox 360 and Microsoft Windows. A self-published DRM-free version with soundtrack included was featured in the Humble Indie Bundle 13.
</item 36>

<item 37>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 37>

<item 38>
Super Genjin 2
, is a 1995 2D platform video game by Hudson Soft for Super Famicom. It is the sequel to "Super Bonk" in the "Bonk" series, and the only platform game in the
series never to be released outside Japan.
</item 38>

<item 39>
Super Mario Bros. 3
Super Mario Bros. 3 is a platform video game developed and published by Nintendo for the Nintendo Entertainment System (NES). It was first released in Japan on
October 23, 1988, and later in North America on February 12, 1990. The game was developed by Nintendo Entertainment Analysis and Development, led by Shigeru
Miyamoto and Takashi Tezuka. Enhanced remakes were later released on the Super NES in 1993 and the Game Boy Advance in 2003. The game has been re-released as a
Virtual Console title for the Wii, Nintendo 3DS, and Wii U consoles.
</item 39>

<item 40>
Dracula Unleashed
Dracula Unleashed is a 1993 video game created by ICOM Simulations and published by Viacom New Media for the Sega CD, Apple Macintosh and DOS platforms.
</item 40>

<item 41>
Kirby's Return to Dream Land
Kirby's Return to Dream Land, released in Europe and Australia as Kirby's Adventure Wii, is a "Kirby" video game and the twelfth platform installment of the
series, developed by HAL Laboratory, and published by Nintendo. While "Kirby's Epic Yarn" was released in 2010, "Kirby's Return to Dream Land" is the first
traditional "Kirby" platforming home console game since "", which was released in 2000 for the Nintendo 64. The title was released in North America on October
24, 2011, in Japan on October 27, 2011, in Europe on November 25, 2011, and in Australia on December 1, 2011.
</item 41>

<item 42>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 42>

<item 43>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 43>

<item 44>
New Super Mario Bros. Wii
New Super Mario Bros. Wii is a 2009 side - scrolling platform video game developed and published by Nintendo for the Wii. A sequel to New Super Mario Bros., the
game was released worldwide in November 2009, and in Japan the following month. A high - definition remastered port for the Nvidia Shield TV was released
exclusively in China in December 2017.
</item 44>

<item 45>
Injured Engine
Injured Engine is a 1984 puzzle game released for the Commodore 64 by Imagic. The player must diagnose problems in a simulated automobile engine; the game aims
to teach how engines work and how engine parts related to each other. It was created by an auto mechanic and a graphic artist. Imagic demonstrated it at the
1984 Consumer Electronics Show. Imagic designed it as part of an educational series that includes "Microsurgeon".
</item 45>

<item 46>
Return to Castle Wolfenstein
The source code for "Return to Castle Wolfenstein" and "Enemy Territory" was released under the GNU General Public License (GPL) on August 12, 2010. The
"ioquake3" developers at icculus.org announced the start of respective engine projects soon after.
</item 46>

<item 47>
Kirby's Dream Land
Kirby's Dream Land is an action platform video game developed by HAL Laboratory and published by Nintendo for the Game Boy. Released in 1992, it is the first
video game in the "Kirby" series and the debut of Kirby. As the inaugural "Kirby" title it created many conventions that would appear in later games in the
series. However, Kirby's iconic copy ability would not appear until "Kirby's Adventure", released less than one year later.
</item 47>

<item 48>
Ricochet Lost Worlds
Ricochet Lost Worlds was developed by Reflexive Entertainment and is the sequel to "Ricochet Xtreme". It features several new bricks, power-ups and background
art. It also has the new "ring" feature, where you try to collect all the rings on each level. If you collect all five rings on every level, you become "Ring
Master" and get the trophy at the end of the game. It is possible to beat the game without getting every ring, but it is less challenging.
</item 48>

<item 49>
Cinematronics
About 1987, Cinematronics was acquired by Tradewest and renamed the Leland Corporation and continued to make arcade and PC game software. Tradewest was bought
out by WMS in 1994 to become their console division.
</item 49>

<item 50>
Traffic Department 2192
Traffic Department 2192 is a top down shooter game for IBM PC, developed by P-Squared Productions and released in 1994 by Safari Software and distributed by
Epic MegaGames. The full game contains three episodes (Alpha, Beta, Gamma), each with twenty missions, in which the player pilots a "hoverskid" about a war-torn
city to complete certain mission objectives. The game was released as freeware under the Creative Commons License CC BY-ND 3.0 in 2007.
</item 50>

<item 51>
Dynamite Dan
Dynamite Dan is a platform game written by Rod Bowkett for the ZX Spectrum and published by Mirrorsoft in 1985. It was ported to the Amstrad CPC, Commodore 64,
and MSX.
</item 51>

<item 52>
Spry Fox
Spry Fox is a video game producing company headquartered in Seattle, United States, that was founded in 2010 by David Edery and Daniel Cook. The company
produced the games Triple Town, a freemium strategy puzzle game with city-building game elements for social networks and mobile devices; Steambirds, a strategy
flying game for mobile devices; Road Not Taken, a roguelike puzzle game; and co-created Realm of the Mad God with Wild Shadow Studios. When Wild Shadow Studios
was acquired by Kabam in June 2012, Spry Fox sold its stake in the game to Kabam as part of the deal.
</item 52>

<item 53>
Nintendo La Rivista Ufficiale
Nintendo La Rivista Ufficiale, also known by the acronym NRU, was the Italian edition of Official Nintendo video game magazine, specializing in all Nintendo
video game consoles and handheld gaming platforms.
</item 53>

<item 54>
GAM-63 RASCAL
The GAM-63 RASCAL was a supersonic air-to-surface missile that was developed by the Bell Aircraft Company. The RASCAL was the United States Air Force's first
nuclear armed standoff missile. The RASCAL was initially designated the ASM-A-2, then re-designated the B-63 in 1951 and finally re-designated the GAM-63 in
1955. The name RASCAL was the acronym for RAdar SCAnning Link, the missile's guidance system. The RASCAL project was cancelled in September 1958.
</item 54>

<item 55>
Super Chinese Fighter EX
Super Chinese Fighter EX is a fighting video game for the Game Boy Color released by Culture Brain in 1999. It is part of the "Super Chinese" series and is the
final "Fighter" game in the series.
</item 55>

<item 56>
Electronic Super Joy
Electronic Super Joy is a platform video game created by Michael Todd. The game is available for Microsoft Windows, OS X, Linux, Nintendo Wii U, PlayStation 4
and Xbox One. A PlayStation Vita release was planned, but later cancelled. The developers have announced plans to publish it on iOS and Android.
</item 56>

<item 57>
Super Mario Bros. 2
Super Mario Bros. 2 is a platform game developed and published by Nintendo for the Nintendo Entertainment System. The game was first released in North America
in October 1988, and in PAL regions the following year. Super Mario Bros. 2 has been remade or re-released for several video game consoles.
</item 57>

<item 58>
Public housing in Singapore
The HDB estimated that from 1959 to 1969, an average of 147,000 housing units -- 80,000 from the current deficit, 20,000 due to the redevelopment of the Central
Area, and 47,000 due to population increase -- would need to be constructed; an average of about 14,000 a year. However, the private sector only had the ability
to provide 2500 per year, and at price levels out of reach of the low - income. The HDB set out to resolve the deficit. Between 1960 and 1965, the HDB built
54,430 housing units. Due to land constraints, high - rise and high - density flats were chosen. By 1965, HDB was able to overcome the worst of the housing
shortage by providing low - cost housing to the lower - income group within the planned period of five years.
</item 58>

<item 59>
Philips CD-i
Nintendo and Philips had established an agreement to co-develop a CD-ROM enhancement for the Super Nintendo Entertainment System due to licensing disagreements
with Nintendo's previous partner Sony (an agreement that produced a prototype console called the SNES-CD). While Philips and Nintendo never released such a
CD-ROM add-on, Philips was still contractually allowed to continue using Nintendo characters.
</item 59>

<item 60>
Xbox 360
Noire. In addition, Xbox 360 versions of cross-platform games were generally considered superior to their PS3 counterparts in 2006 and 2007, due in part to the
difficulties of programming for the PS3.
</item 60>

<item 61>
.700 Nitro Express
The .700 Nitro Express (17.8×89mmR) is a big game rifle cartridge made by Holland & Holland, London, England. It was developed in 1988 by Jim Bell and William
Feldstein and built by H&H. Feldstein had tried unsuccessfully to get H&H to build a .600 Nitro Express for him, but they had already ceased production.
However, when Bell and Feldstein produced the entirely new .700 Nitro Express cartridge, they were able to attract the interest of H&H, which was looking for a
new big-bore cartridge. After production began, the backlog of orders was so great that it continued to 2007 and H&H restarted the production of .600 Nitro
Express guns.
</item 61>

<item 62>
CP/M-86
CP/M-86 was a version of the CP/M operating system that Digital Research (DR) made for the Intel 8086 and Intel 8088. The system commands are the same as in
CP/M-80. Executable files used the relocatable .CMD file format. Digital Research also produced a multi-user multitasking operating system compatible with
CP/M-86, MP/M-86, which later evolved into Concurrent CP/M-86. When an emulator was added to provide PC DOS compatibility, the system was renamed Concurrent
DOS, which later became Multiuser DOS, of which REAL/32 is the latest incarnation. The DOS Plus, FlexOS, and DR DOS families of operating systems started as
derivations of Concurrent DOS as well.
</item 62>

<item 63>
Philips CD-i
Philips at first marketed CD-i as a family entertainment product, and avoided mentioning video games to not compete against game consoles. Early software
releases focused heavily on educational, music, and self-improvement titles, with only a few games, many of them adaptations of board games such as Connect
Four. However, the system was handily beaten in the market for multimedia devices by cheap low-end PCs, and the games were the best-selling software. By 1993
Philips encouraged MS-DOS and console developers to create games, introduced a $250 peripheral with more memory and support for full-motion video, and added to
new consoles a second controller port for multiplayer games.The attempts to develop a foothold in the games market were unsuccessful, as the system was designed
strictly as a multimedia player and thus was under-powered compared to other gaming platforms on the market in most respects. Earlier CD-i games included
entries in popular Nintendo franchises, although those games were not developed by Nintendo. Specifically, a Mario game (titled Hotel Mario), and three Legend
of Zelda games were released: Zelda: The Wand of Gamelon, Link: The Faces of Evil and Zelda's Adventure.
</item 63>

<item 64>
Battle Clash
Battle Clash is a mecha-themed light gun shooting game produced by Nintendo and Intelligent Systems and released for the Super Nintendo Entertainment System in
1992. The game supports the Super Nintendo's light gun, the Super Scope. It was followed by "" during the following year.
</item 64>

<item 65>
Baseball in Japan
The first Japanese professional league was formed in 1936, and by 1950 had grown big enough to divide into two leagues, known as Nippon Professional Baseball
(NPB). (It is called Puro Yakyū (プロ野球), which simply is a translation of professional baseball.) The Central League included the established teams, and the
Pacific League was made up of new teams and players. The Pacific League uses the designated hitter style of play. The pro baseball season is eight months long
with games beginning in April. Teams play 144 games (as compared to the 162 games of the American major league teams), followed by a playoff system, culminating
in a championship held in October, known as the Japan Series.
</item 65>

<item 66>
Too Human
Too Human is an action role-playing game developed by Canadian developer Silicon Knights and published by Microsoft Studios for the Xbox 360 in August 2008. The
game is notable for having remained in development hell for almost ten years, originally planned for release on the Sony PlayStation in 1999. Development later
went into the Nintendo GameCube in 2000, before eventually selling the rights to Microsoft in 2005 and becoming an Xbox 360 exclusive.
</item 66>

<item 67>
Wario Land: Super Mario Land 3
Wario Land: Super Mario Land 3 is a platform game developed by Nintendo for the Game Boy in 1994. It is the first video game to feature Wario as both a playable
character and the main character, as well as the first appearance of Captain Syrup and her Brown Sugar Pirates, recurring villains in the "Wario Land" series.
</item 67>

<item 68>
Drac's Night Out
Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo
Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
</item 68>

<item 69>
H.I.V.E. (series)
Higher Institute of Villainous Education (2006) The Overlord Protocol (2007) Escape Velocity (2008) Interception Point / Spook's Tale (2009) (World Book day
Special, only 60 pages long and accompanied with other book) Dreadnought (2009) Rogue (2010) Zero Hour (2012) Aftershock (2014) Deadlock (2015)
</item 69>

<item 70>
NBA Jam 2002
NBA Jam 2002 is a sports Game Boy Advance game made by Acclaim Entertainment as licensed basketball simulation for the 2002-2003 NBA season. It was the
follow-up to "NBA Jam 2001" and was the last game in the "NBA Jam" series to mention a year in its title.
</item 70>

<item 71>
NFL (video game)
NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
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
Sega Genesis
The Sega Genesis, known as the Mega Drive in regions outside of North America, is a 16 - bit home video game console developed and sold by Sega. The Genesis was
Sega's third console and the successor to the Master System. Sega released the console as the Mega Drive in Japan in 1988, followed by North America as the
Genesis in 1989. In 1990, the console was distributed as the Mega Drive by Virgin Mastertronic in Europe, Ozisoft in Australasia, and Tectoy in Brazil. In South
Korea, the systems were distributed by Samsung as the Super Gam * Boy and later the Super Aladdin Boy.
</item 73>

<item 74>
Stunt Race FX
Stunt Race FX, known in Japan as , is a cartoon-style, 3D-racing video game developed by Nintendo EAD with the assistance of Argonaut Software and published by
Nintendo for the Super NES. It was the second game to use the 3D-centric Super FX powered GSU-1.
</item 74>

<item 75>
Chakan: The Forever Man
Chakan: The Forever Man is a Sega Mega Drive/Genesis and Game Gear video game published by Sega of America during December 8, 1992. The game featured an
uncommonly dark premise for the time of its release, which saw the home console market flooded with licensed platformers based on family-friendly media.
</item 75>

<item 76>
Beach Head 2000
Beach Head 2000 is a first-person shooter game developed by Digital Fusion. It was originally released by WizardWorks for Microsoft Windows and MacSoft for Mac
OS as a "value-priced" release. A loose remake of the 1983 computer game "Beach Head", it shared a similar premise, as players defend a beach against attack
utilizing a variety of weapons. A version of the game was also produced for video arcades by Tsunami Visual Technologies, available in various motion simulation
cabinets and Digital Fusion continues to sell the Windows version as a download via its website.
</item 76>

<item 77>
Groove Games
Groove Games was a Canadian developer and publisher of video game. Established in 2001, Groove Games had published more than 20 retail game titles on the PC,
Xbox, and PlayStation 2 platforms.
</item 77>

<item 78>
Little Samson
Little Samson, known in Japan as , is a 1992 action platformer video game developed by Takeru and published by Taito Corporation for the Nintendo Entertainment
System.
</item 78>

<item 79>
Super Smash Bros.
The gameplay objective differs from that of traditional fighters by aiming to knock opponents off of the stage instead of depleting life bars. The original
Super Smash Bros., released in 1999 for the Nintendo 64, had a small budget and was originally a Japan - only release, but its domestic success led to a
worldwide release. The series achieved even greater success with the release of Super Smash Bros. Melee, which was released in 2001 for the GameCube and became
the best - selling game on that system. A third installment, Super Smash Bros. Brawl, was released in 2008 for the Wii. Although HAL Laboratory has been the
developer of the first two titles, the third game was developed through the collaboration of several companies. The fourth and fifth installments, Super Smash
Bros. for Nintendo 3DS and Wii U, were released in 2014 for the Nintendo 3DS and Wii U, respectively. The 3DS installment was the first series title to be
released on a handheld platform.
</item 79>

<item 80>
Caliber .50
Caliber .50 is a 1989 scrolling shooter arcade game developed by SETA Corporation. A port of the game was released for the Sega Genesis in 1991.
</item 80>

<item 81>
Super Nintendo Entertainment System
The Super Nintendo Entertainment System (officially abbreviated the Super NES[b] or SNES[c], and commonly shortened to Super Nintendo[d]) is a 16-bit home video
game console developed by Nintendo that was released in 1990 in Japan and South Korea, 1991 in North America, 1992 in Europe and Australasia (Oceania), and 1993
in South America. In Japan, the system is called the Super Famicom (Japanese: スーパーファミコン, Hepburn: Sūpā Famikon?, officially adopting the abbreviated name of its
predecessor, the Family Computer), or SFC for short. In South Korea, it is known as the Super Comboy (슈퍼 컴보이 Syupeo Keomboi) and was distributed by Hyundai
Electronics. Although each version is essentially the same, several forms of regional lockout prevent the different versions from being compatible with one
another. It was released in Brazil on September 2, 1992, by Playtronic.
</item 81>

<item 82>
Xbox 360
The Xbox 360's advantage over its competitors was due to the release of high profile titles from both first party and third party developers. The 2007 Game
Critics Awards honored the platform with 38 nominations and 12 wins – more than any other platform. By March 2008, the Xbox 360 had reached a software attach
rate of 7.5 games per console in the US; the rate was 7.0 in Europe, while its competitors were 3.8 (PS3) and 3.5 (Wii), according to Microsoft. At the 2008
Game Developers Conference, Microsoft announced that it expected over 1,000 games available for Xbox 360 by the end of the year. As well as enjoying exclusives
such as additions to the Halo franchise and Gears of War, the Xbox 360 has managed to gain a simultaneous release of titles that were initially planned to be
PS3 exclusives, including Devil May Cry, Ace Combat, Virtua Fighter, Grand Theft Auto IV, Final Fantasy XIII, Tekken 6, Metal Gear Solid : Rising, and L.A.
Noire.
</item 82>

<item 83>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 83>

<item 84>
Tokimeki Memorial Girl's Side: 3rd Story
Tokimeki Memorial Girl's Side: 3rd Story is the 2010 sequel to "" and the seventh main game in Konami's "Tokimeki Memorial" dating sim series. An enhanced port
to the PlayStation Portable featuring additional content and titled Tokimeki Memorial Girl's Side Premium ~3rd Story~ was released in 2012. This game was the
first game in the Tokimeki Memorial series to be released on PSP.
</item 84>

<item 85>
Celeste (video game)
Noel Berry (Skytorn) and Matt Thorson (TowerFall) created a prototype of Celeste in four days during a game jam, now named Celeste Classic. The result was a
difficult platformer with 30 levels for the Pico-8 fantasy video game console designed for speedrunning and precision reflexes. Kill Screen noted that the game
was a departure from Thorson's TowerFall, and had more in common with the game mechanics of his older games and Super Mario Maker work. The developers also took
inspiration from difficult, Super Nintendo-era platformers. Berry and Thorson developed the game into a standalone release with over 200 rooms spread between
eight chapters. They livestreamed parts of their development process on Twitch. The game was also demoed at the 2016 PAX West Indie Megabooth. Celeste released
on Nintendo Switch, PlayStation 4, Xbox One, Windows, Linux and macOS on January 25, 2018. The original Pico-8 prototype is included in the game as an
unlockable minigame. The game will eventually receive a limited collector's edition.
</item 85>

<item 86>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 86>

<item 87>
World Series Baseball (video game)
Sega Sports' World Series Baseball, or simply World Series Baseball, is a sports game developed by BlueSky Software and published by Sega for the Genesis/Mega
Drive and Game Gear. It is the first game in the series and was originally released in 1994. A version for the Sega 32X, "World Series Baseball starring Deion
Sanders", would follow in 1995.
</item 87>

<item 88>
Mego Corporation
In 1982 Mego filed for bankruptcy, and by 1983, the Mego Corporation ceased to exist; today, Mego dolls and playsets can be highly prized collectibles, with
some fetching hundreds, or even in some cases, thousands of dollars (depending on rarity) in the collectibles market. In July 2018, the newly-reformed Mego
Corporation announced they would be producing a limited run of their classic style clothed dolls in their traditional 1/9 scale, as well as some 1/5 figures
sold exclusively through Target. These dolls, which include recreations of dolls released in the 1970s, began seeing release later in the year.
</item 88>

<item 89>
Five Nights at Freddy's
The first Five Nights at Freddy's game was released via Desura on August 8, 2014. On August 20, 2014, after it was approved by the service's crowdsourcing
platform Greenlight, Five Nights at Freddy's was also released via Steam. The games that followed were released on November 10, 2014; March 2, 2015; July 23,
2015; October 7, 2016; and December 4, 2017, respectively. A spin - off of the series, FNaF World was announced on a Steam post by Cawthon in September 2015,
and was released in January 2017. Cawthon releases most pictorial teasers of his games to his website, ``Scott Games '', and releases teaser trailers on his
YouTube channel.
</item 89>

<item 90>
Tetrisphere
Tetrisphere is a falling block puzzle video game for the Nintendo 64 (N64) console. Developed by Canadian company H2O Entertainment, a nearly complete version
of the game was originally slated for release on the Atari Jaguar in early 1995. After Nintendo obtained its publishing rights, "Tetrisphere" was reworked for
the N64 and released on the platform in North America on August 11, 1997, and the PAL regions in February 1998.
</item 90>

<item 91>
Nintendo Entertainment System
The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was
initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom
(ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In
South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was
succeeded by the Super Nintendo Entertainment System.
</item 91>

<item 92>
International Karate +
International Karate +, often abbreviated as IK+, is a karate fighting video game published in 1987 by System 3, originally for the Commodore 64, Amstrad CPC
and ZX Spectrum. It has since been ported to a number of other platforms. The Commodore 64 version was released in the U.S. under the title Chop N' Drop.
</item 92>

<item 93>
Samurai
Following the Battle of Hakusukinoe against Tang China and Silla in 663 AD that led to a Japanese retreat from Korean affairs, Japan underwent widespread
reform. One of the most important was that of the Taika Reform, issued by Prince Naka no Ōe (Emperor Tenji) in 646 AD. This edict allowed the Japanese
aristocracy to adopt the Tang dynasty political structure, bureaucracy, culture, religion, and philosophy. As part of the Taihō Code, of 702 AD, and the later
Yōrō Code, the population was required to report regularly for census, a precursor for national conscription. With an understanding of how the population was
distributed, Emperor Mommu introduced a law whereby 1 in 3–4 adult males was drafted into the national military. These soldiers were required to supply their
own weapons, and in return were exempted from duties and taxes. This was one of the first attempts by the Imperial government to form an organized army modeled
after the Chinese system. It was called "Gundan-Sei" (軍団制) by later historians and is believed to have been short-lived.[citation needed]
</item 93>

<item 94>
Yoshi's Story
Yoshi's Story is a side-scrolling platform game published and developed by Nintendo for the Nintendo 64. It was first released in Japan in December 1997, and
worldwide the following year. It was re-released on the Wii's Virtual Console service in 2007, and later for the Wii U's Virtual Console in 2016.
</item 94>

<item 95>
Sonic the Hedgehog (1991 video game)
Sonic the Hedgehog is a platform video game developed by Sonic Team and published by Sega for the Sega Genesis console. The game was first released in North
America in June 1991, and in PAL regions and Japan the following month. The game features an anthropomorphic hedgehog named Sonic in a quest to defeat Doctor
Robotnik, a scientist who has imprisoned animals in robots and stolen the magical Chaos Emeralds. Sonic the Hedgehog's gameplay involves collecting rings as a
form of health and a simple control scheme, with jumping and attacking controlled by a single button.
</item 95>

<item 96>
Nintendo Entertainment System
Nintendo's near monopoly on the home video game market left it with a degree of influence over the industry. Unlike Atari, which never actively courted
third-party developers (and even went to court in an attempt to force Activision to cease production of Atari 2600 games), Nintendo had anticipated and
encouraged the involvement of third-party software developers; strictly, however, on Nintendo's terms. Some of the Nintendo platform-control measures were
adopted by later console manufacturers such as Sega, Sony, and Microsoft, although not as stringent.
</item 96>

<item 97>
Pokémon Omega Ruby and Alpha Sapphire
Omega Ruby and Alpha Sapphire were released in Japan, North America, and Australia on November 21, 2014, exactly twelve years after the release date of the
original Ruby and Sapphire, while the European release was one week later on November 28, 2014.
</item 97>

<item 98>
Yoshi's Woolly World
Yoshi's Woolly World is a side-scrolling platformer video game developed by Good-Feel and published by Nintendo for the Wii U. The game is the seventh main
entry in the "Yoshi" series of games, the first home console title in the series since 1997's "Yoshi's Story," as well as the spiritual successor to 2010's
"Kirby's Epic Yarn." The game was released worldwide throughout 2015. A port for the Nintendo 3DS, known as Poochy & Yoshi's Woolly World, was released
worldwide in early 2017.
</item 98>

<item 99>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 99>

<item 100>
Dragon Knight 4
Dragon Knight 4 (ドラゴンナイト４) is an erotic role-playing video game developed by ELF Corporation and released only in Japan for several platforms between 1994 and
1997. In 1994, the game first became available for PC MS-DOS, NEC PC-9801 and X68000, with a censored version ported to the Super Nintendo Entertainment System
in 1996 and later to the PC-FX, PlayStation and Sega Saturn in 1997. It was also adapted into illustrated novels and an anime miniseries.
</item 100>
=== END ITEM id=3faab326899e4aaa ===

=== ITEM id=176d6d1b43ec7a9a ===
Gold sentences and facts:
Sentence 0: Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and with him the rule of the House of Barcelona came to an end.
  Fact 0.0: Martin the Humane (29 July 1356 – 31 May 1410) was also called the Elder and the Ecclesiastic.
  Fact 0.1: Martin the Humane was King of Aragon, Valencia, Sardinia and Corsica.
  Fact 0.2: Martin the Humane was Count of Barcelona from 1396.
  Fact 0.3: Martin the Humane was King of Sicily from 1409 (as Martin II).
  Fact 0.4: Martin the Humane failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna.
  Fact 0.5: With that failure, the rule of the House of Barcelona came to an end.
Sentence 1: Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 92 inhabitants.
  Fact 1.0: Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain.
  Fact 1.1: According to the 2004 census (INE), Bordalba has a population of 92 inhabitants.
Sentence 2: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous Conciergerie, former palace of the kings of France, in Paris.
  Fact 2.0: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite.
  Fact 2.1: The Palais des Papes and the Royal palace of Olite were built during the 13th and 14th centuries for the kings of Navarre.
  Fact 2.2: The Malbork Castle was built for the master of the Teutonic order.
  Fact 2.3: The Malbork Castle is an example of Brick Gothic architecture.
  Fact 2.4: Partial survivals of former royal residences include the Doge's Palace of Venice.
  Fact 2.5: Partial survivals of former royal residences include the Palau de la Generalitat in Barcelona.
  Fact 2.6: The Palau de la Generalitat was built in the 15th century for the kings of Aragon.
  Fact 2.7: Partial survivals of former royal residences include the famous Conciergerie, former palace of the kings of France, in Paris.

Retrieved items:
<item 1>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 1>

<item 2>
Josep Domènech i Estapà
Catalana de Gas i electricitat building and water tower (1908), the Church of Our Lady of Carmen (Església de la Mare de Déu del Carme) and Carmelite convent
(1910-1921, finished by his son Josep Domènech i Mansana) and Magoria station (1912). He also headed the construction of the Hospital Clínic (1895-1906), based
on a design by Ignasi C. Bartrolí (1881). In the town of Viladrau, he built the Hotel Bofill (1898).
</item 2>

<item 3>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 3>

<item 4>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 4>

<item 5>
Josep Domènech i Estapà
His works in Barcelona include the church of Sant Andreu del Palomar (1881, with Pere Falqués), Teatre Poliorama and Reial Acadèmia de les Ciències (1883),
Palau de la Justícia - Palace of Justice courthouse (1887-1908, with Enric Sagnier i Villavecchia), Palau Montaner, now the Delegación del Gobierno Español
(Delegation of the Spanish Government) in Barcelona (1889-1896, with Lluís Domènech i Montaner), the University of Barcelona's Faculty of Medicine (1904),
Modelo prison (1904, with Salvador Vinyals i Sabaté), the Amparo de Santa Lucía / Empar de Santa Llúcia home for the blind, which eventually became the Museu de
la Ciència de Barcelona, now known as CosmoCaixa Barcelona (1904-1909), the Fabra Observatory (1906), Catalana de Gas i electricitat building and water tower
(1908),
</item 5>

<item 6>
Barizo
Barizo is a fishing town in the northern part of Spain, specifically along the Costa da Morte in the province of A Coruña in the autonomous region of Galicia.
</item 6>

<item 7>
Museu d'Art Jaume Morera
The Museu d'Art Jaume Morera (Jaume Morera Art Museum) is a museum in Lleida (Catalonia) created by the Diputació de Lleida and the Lleida City Council ("La
Paeria") with the collaboration of the painter Jaume Morera i Galícia. It is the museum of modern and contemporary art of the city of Lleida. Today is
municipally owned and receives financial support from the "Diputació de Lleida" and the Department of Culture of the Generalitat of Catalonia. Its entrance is
free.
</item 7>

<item 8>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 8>

<item 9>
Palau Güell
The Palau Güell (, ) is a mansion designed by the architect Antoni Gaudí for the industrial tycoon Eusebi Güell and built between 1886 and 1888. It is situated
on the Carrer Nou de la Rambla, in the El Raval neighbourhood of the city of Barcelona in Catalonia, Spain. It is part of the UNESCO World Heritage Site "Works
of Antoni Gaudí".
</item 9>

<item 10>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 10>
=== END ITEM id=176d6d1b43ec7a9a ===
