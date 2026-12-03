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

=== ITEM id=2780c0a2b6dc11d8 ===
Gold sentences and facts:
Sentence 0: To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on 16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
  Fact 0.0: NEC Home Electronics launched the PC Engine in 1987 to compete with the popular Family Computer in Japan.
  Fact 0.1: Sega Enterprises followed suit by launching the Mega Drive in 1988.
  Fact 0.2: The PC Engine was launched in North America in 1989 as the TurboGrafx-16.
  Fact 0.3: The Mega Drive was launched in North America in 1989 as the Genesis.
  Fact 0.4: Both the PC Engine and the Mega Drive were built on 16-bit architectures.
  Fact 0.5: Both the PC Engine and the Mega Drive offered improved graphics and sound over the 8-bit NES.
  Fact 0.6: It took several years for Sega's system to become successful.
  Fact 0.7: Nintendo executives were in no rush to design a new system.
  Fact 0.8: Nintendo executives reconsidered when they began to see their dominance in the market slipping.
Sentence 1: Bigfoot is a racing video game released in July 1990 for the Nintendo Entertainment System. It was developed by Beam Software and published by Acclaim. The game was advertised by the legendary monster truck of the same name in the cartoon segment of the 1990 television show, "Video Power", titled "The Power Team". The show also often used sound effects for the actions of not only Bigfoot, but others as well.
  Fact 1.0: Bigfoot is a racing video game.
  Fact 1.1: Bigfoot was released in July 1990 for the Nintendo Entertainment System.
  Fact 1.2: Bigfoot was developed by Beam Software.
  Fact 1.3: Bigfoot was published by Acclaim.
  Fact 1.4: The game was advertised by the legendary monster truck of the same name.
  Fact 1.5: The advertisement appeared in the cartoon segment of the 1990 television show 'Video Power'.
  Fact 1.6: The cartoon segment was titled 'The Power Team'.
  Fact 1.7: The show also often used sound effects for the actions of Bigfoot.
  Fact 1.8: The show also often used sound effects for the actions of others.
Sentence 2: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 2.0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console.
  Fact 2.1: The NES was developed and manufactured by Nintendo.
  Fact 2.2: The NES was initially released in Japan as the Family Computer (also known as Famicom, abbreviated as FC).
  Fact 2.3: The Family Computer was released in Japan on July 15, 1983.
  Fact 2.4: The NES was later released in North America during 1985.
  Fact 2.5: The NES was later released in Europe during 1986.
  Fact 2.6: The NES was later released in Australia in 1987.
  Fact 2.7: In South Korea, the NES was known as the Hyundai Comboy.
  Fact 2.8: In South Korea, the Hyundai Comboy was distributed by SK Hynix.
  Fact 2.9: SK Hynix was then known as Hyundai Electronics.
  Fact 2.10: The NES was succeeded by the Super Nintendo Entertainment System.

Retrieved items:
<item 1>
Dracula Unleashed
Dracula Unleashed is a 1993 video game created by ICOM Simulations and published by Viacom New Media for the Sega CD, Apple Macintosh and DOS platforms.
</item 1>

<item 2>
The 6th Day
The 6th Day is a 2000 American science fiction action film directed by Roger Spottiswoode and starring Arnold Schwarzenegger, Tony Goldwyn, Michael Rapaport and
Robert Duvall. In the film, a family man of the future is illegally cloned by accident as part of a vast conspiracy involving a shady billionaire businessman,
and is thrust into a struggle to clear his name and protect his family from the conspirators who seek to keep the cloning a secret. The title refers to the
Christian Genesis creation narrative, where God created mankind on the sixth day. The film was Terry Crews' acting debut.
</item 2>

<item 3>
Grand Theft Auto V
A re-release of the game was announced for Microsoft Windows (PC), PlayStation 4 and Xbox One at E3 2014. This enhanced version features an increased draw
distance, finer texture details, denser traffic, upgraded weather effects, and new wildlife and vegetation. It includes a new on-foot first-person view option,
which required the development team to overhaul the animation system to accommodate first-person gameplay. The PlayStation 4 and Xbox One versions were released
on 18 November 2014. The PC version, initially scheduled for simultaneous release with the console versions, was delayed until 14 April 2015. According to
Rockstar, it required extra development time for "polish". The PC version is capable of 60 frames per second gameplay at 4K resolution, and the Rockstar Editor
lets players capture and edit gameplay videos. Plans to develop single-player downloadable content were later scrapped as the team focused resources on Grand
Theft Auto Online and Red Dead Redemption 2.
</item 3>

<item 4>
Chakan: The Forever Man
Chakan: The Forever Man is a Sega Mega Drive/Genesis and Game Gear video game published by Sega of America during December 8, 1992. The game featured an
uncommonly dark premise for the time of its release, which saw the home console market flooded with licensed platformers based on family-friendly media.
</item 4>

<item 5>
Little Samson
Little Samson, known in Japan as , is a 1992 action platformer video game developed by Takeru and published by Taito Corporation for the Nintendo Entertainment
System.
</item 5>

<item 6>
Sonic the Hedgehog (1991 video game)
Sonic the Hedgehog is a platform video game developed by Sonic Team and published by Sega for the Sega Genesis console. The game was first released in North
America in June 1991, and in PAL regions and Japan the following month. The game features an anthropomorphic hedgehog named Sonic in a quest to defeat Doctor
Robotnik, a scientist who has imprisoned animals in robots and stolen the magical Chaos Emeralds. Sonic the Hedgehog's gameplay involves collecting rings as a
form of health and a simple control scheme, with jumping and attacking controlled by a single button.
</item 6>

<item 7>
Xbox 360
The Xbox 360's advantage over its competitors was due to the release of high profile titles from both first party and third party developers. The 2007 Game
Critics Awards honored the platform with 38 nominations and 12 wins – more than any other platform. By March 2008, the Xbox 360 had reached a software attach
rate of 7.5 games per console in the US; the rate was 7.0 in Europe, while its competitors were 3.8 (PS3) and 3.5 (Wii), according to Microsoft. At the 2008
Game Developers Conference, Microsoft announced that it expected over 1,000 games available for Xbox 360 by the end of the year. As well as enjoying exclusives
such as additions to the Halo franchise and Gears of War, the Xbox 360 has managed to gain a simultaneous release of titles that were initially planned to be
PS3 exclusives, including Devil May Cry, Ace Combat, Virtua Fighter, Grand Theft Auto IV, Final Fantasy XIII, Tekken 6, Metal Gear Solid : Rising, and L.A.
Noire.
</item 7>

<item 8>
Genesis Motor
Genesis Motors is the luxury vehicle division of the South Korean vehicle manufacturer Hyundai Motor Group. Initially envisioned along with the plan for
Hyundai's new luxury sedan Hyundai Genesis in 2004, the Genesis brand was officially announced as a standalone marque on 4 November 2015.
</item 8>

<item 9>
Microsoft Dangerous Creatures
Microsoft Dangerous Creatures is a discontinued educational programme by Microsoft Home. It was designed for Windows 3.1 and first published in August 1994. It
was included in the "Microsoft Home bundle pack" along with 'Encarta', 'Works Multimedia', Money and 'Arcade & Best of Windows Entertainment Pack'.
</item 9>

<item 10>
When Dinosaurs Roamed America
When Dinosaurs Roamed America (shortened to When Dinosaurs Roamed outside of the U.S.) is a two-hour American television program (produced in the style of a
traditional nature documentary) that first aired on the Discovery Channel on July 15, 2001. The show features the reign of the dinosaurs in America over the
course of more than 160 million years, through five different segments, each with their own variety of flora and fauna. Unlike "Walking with Dinosaurs", the
show's creatures are almost entirely composed of computer-generated imagery, and is also one of the first documentaries to depict dromaeosaurs and
therizinosaurs with nearly full coats of feathers.
</item 10>

<item 11>
Sega Genesis
The Sega Genesis, known as the Mega Drive in regions outside of North America, is a 16 - bit home video game console developed and sold by Sega. The Genesis was
Sega's third console and the successor to the Master System. Sega released the console as the Mega Drive in Japan in 1988, followed by North America as the
Genesis in 1989. In 1990, the console was distributed as the Mega Drive by Virgin Mastertronic in Europe, Ozisoft in Australasia, and Tectoy in Brazil. In South
Korea, the systems were distributed by Samsung as the Super Gam * Boy and later the Super Aladdin Boy.
</item 11>

<item 12>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 12>

<item 13>
Dynamite Dan
Dynamite Dan is a platform game written by Rod Bowkett for the ZX Spectrum and published by Mirrorsoft in 1985. It was ported to the Amstrad CPC, Commodore 64,
and MSX.
</item 13>

<item 14>
Celeste (video game)
Noel Berry (Skytorn) and Matt Thorson (TowerFall) created a prototype of Celeste in four days during a game jam, now named Celeste Classic. The result was a
difficult platformer with 30 levels for the Pico-8 fantasy video game console designed for speedrunning and precision reflexes. Kill Screen noted that the game
was a departure from Thorson's TowerFall, and had more in common with the game mechanics of his older games and Super Mario Maker work. The developers also took
inspiration from difficult, Super Nintendo-era platformers. Berry and Thorson developed the game into a standalone release with over 200 rooms spread between
eight chapters. They livestreamed parts of their development process on Twitch. The game was also demoed at the 2016 PAX West Indie Megabooth. Celeste released
on Nintendo Switch, PlayStation 4, Xbox One, Windows, Linux and macOS on January 25, 2018. The original Pico-8 prototype is included in the game as an
unlockable minigame. The game will eventually receive a limited collector's edition.
</item 14>

<item 15>
Kirby's Dream Land
Kirby's Dream Land is an action platform video game developed by HAL Laboratory and published by Nintendo for the Game Boy. Released in 1992, it is the first
video game in the "Kirby" series and the debut of Kirby. As the inaugural "Kirby" title it created many conventions that would appear in later games in the
series. However, Kirby's iconic copy ability would not appear until "Kirby's Adventure", released less than one year later.
</item 15>

<item 16>
The Mysterious Monsters
The Mysterious Monsters (also known as Bigfoot: The Mysterious Monster) is a 1976 documentary film written and directed by Robert Guenette about the cryptids
Bigfoot, the Loch Ness Monster, and the Yeti. The film was later featured in an episode of "Cinema Insomnia".
</item 16>

<item 17>
Star Trek: Birth of the Federation
Star Trek: Birth of the Federation (also known as Star Trek: The Next Generation: Birth of the Federation and Birth of the Federation) is a 4X turn-based
strategy video game developed by MicroProse and published by Hasbro Interactive. The game was initially released on May 25, 1999 for Windows personal computers.
</item 17>

<item 18>
Insanely Twisted Shadow Planet
Insanely Twisted Shadow Planet is a shooter puzzle video game developed by Shadow Planet Productions (Fuelcell Games/Gagne International) and published by
Microsoft Studios for Xbox 360 and Microsoft Windows. A self-published DRM-free version with soundtrack included was featured in the Humble Indie Bundle 13.
</item 18>

<item 19>
Allosaurus
In 1991  "Big Al" (MOR 693), a 95% complete, partially articulated specimen of Allosaurus was discovered. It measured about 8 meters (about 26 ft) in length.
MOR 693 was excavated near Shell, Wyoming, by a joint Museum of the Rockies and University of Wyoming Geological Museum team. This skeleton was discovered by a
Swiss team, led by Kirby Siber. In 1996 the same team discovered a second Allosaurus, "Big Al Two", which is the best preserved skeleton of its kind to date.The
completeness, preservation, and scientific importance of this skeleton gave "Big Al" its name; the individual itself was below the average size for Allosaurus
fragilis, and was a subadult estimated at only 87% grown. The specimen was described by Breithaupt in 1996. Nineteen of its bones were broken or showed signs of
infection, which may have contributed to "Big Al's" death. Pathologic bones included five ribs, five vertebrae, and four bones of the feet; several damaged
bones showed osteomyelitis, a bone infection.
</item 19>

<item 20>
Alien (franchise)
Several novelizations of each of the six films and some comic books as well as original canonical novels based on the franchise have been released. The original
novels include Alien: Out of the Shadows, Alien: Sea of Sorrows, Alien: River of Pain, marketed as the Canonical Alien Trilogy and the short story collection
Aliens: Bug Hunt. Out of the Shadows and River of Pain were adapted into audio dramas in 2016 & 2017 respectively released on the Alien Day of the respective
year. Alan Dean Foster published Alien: Covenant -- Origins, a novel set between the events of Prometheus and Alien: Covenant
</item 20>

<item 21>
World Series Baseball (video game)
Sega Sports' World Series Baseball, or simply World Series Baseball, is a sports game developed by BlueSky Software and published by Sega for the Genesis/Mega
Drive and Game Gear. It is the first game in the series and was originally released in 1994. A version for the Sega 32X, "World Series Baseball starring Deion
Sanders", would follow in 1995.
</item 21>

<item 22>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 22>

<item 23>
Super Gem Fighter Mini Mix
Super Gem Fighter Mini Mix, released in Japan as , is a Japanese children's fighting video game released by Capcom in 1997 for the CPS II arcade system. It was
ported to the PlayStation (which retained the "Pocket Fighter" title for its American and European release), Sega Saturn, and WonderSwan (in Japan only), as
well as PlayStation 2 as a part of the "SFA"-themed compilation title, "Street Fighter Alpha Anthology".
</item 23>

<item 24>
Nintendo Entertainment System
Nintendo was not as restrictive as Sega, which did not permit third-party publishing until Mediagenic in late summer 1988. Nintendo's intention, however, was to
reserve a large part of NES game revenue for itself. Nintendo required that they be the sole manufacturer of all cartridges, and that the publisher had to pay
in full before the cartridges for that game be produced. Cartridges could not be returned to Nintendo, so publishers assumed all the risk. As a result, some
publishers lost more money due to distress sales of remaining inventory at the end of the NES era than they ever earned in profits from sales of the games.
Because Nintendo controlled the production of all cartridges, it was able to enforce strict rules on its third-party developers, which were required to sign a
contract by Nintendo that would obligate these parties to develop exclusively for the system, order at least 10,000 cartridges, and only make five games per
year. A 1988 shortage of DRAM and ROM chips also reportedly caused Nintendo to only permit 25% of publishers' requests for cartridges. This was an average
figure, with some publishers receiving much higher amounts and others almost none.
</item 24>

<item 25>
Gemini Division
Gemini Division is an American science fiction series of five- to seven-minute long episodes created by Electric Farm Entertainment which went into production
in March 2008. Based on an original story by Brent Friedman the online series was developed by Joshua Stern. The show currently airs on NBC.com as part of their
online content lineup. The series began August 18, 2008. The series stars Rosario Dawson, who worked with Electric Farm Entertainment on the Webby nominated
cult internet series "Afterworld". J Alex Reed and Duane Loose will be showrunners, while Brent Friedman and Stan Rowgow serve as executive producers. The
writing staff includes Brent Friedman, Andy Black, Lawrence Frank, and Jacqui Zambrano. Stan Rogow is also credited as Director and is presumed to direct a
number of the episodes with the rest being directed by Neal Israel. Web content development is being managed by producers Ben Raab and Deric Hugues web content
producers.
</item 25>

<item 26>
Atomic Playboys
Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus
tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by
surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
</item 26>

<item 27>
Electronic Super Joy
Electronic Super Joy is a platform video game created by Michael Todd. The game is available for Microsoft Windows, OS X, Linux, Nintendo Wii U, PlayStation 4
and Xbox One. A PlayStation Vita release was planned, but later cancelled. The developers have announced plans to publish it on iOS and Android.
</item 27>

<item 28>
Dinosaur!
Dinosaur! is a 1985 American television documentary film about dinosaurs. It was first broadcast in the United States on November 5, 1985, on CBS. Directed by
Robert Guenette and written by Steven Paul Mark, "Dinosaur!" was hosted by the American actor Christopher Reeve, who some years before had played the leading
role of "Superman".
</item 28>

<item 29>
Assassin's Creed IV: Black Flag
As is the case in previous games in the Assassin's Creed series, the story is divided into two intertwined halves, with one in the present day, one in a
historical setting, and the events of each influencing the other. Although the present - day story had previously established that an Animus was required to
view one's ancestors memories, the ending of Assassin's Creed III reveals that Abstergo can now view a host's genetic memories simply by sequencing the host's
DNA. As such, the player character is hired by Abstergo Entertainment to investigate a pivotal character in Desmond's ancestry, the Assassin Edward Kenway. A
notorious pirate and privateer operating during the Golden Age of Piracy, Kenway's story is set in the Caribbean, and mixes open - ended ship - based
exploration with combat and land - based adventures in Cuba and Jamaica, and on a number of Caribbean islands, parts of southern Florida and eastern Mexico.
</item 29>

<item 30>
Nintendo Entertainment System
Nintendo's near monopoly on the home video game market left it with a degree of influence over the industry. Unlike Atari, which never actively courted
third-party developers (and even went to court in an attempt to force Activision to cease production of Atari 2600 games), Nintendo had anticipated and
encouraged the involvement of third-party software developers; strictly, however, on Nintendo's terms. Some of the Nintendo platform-control measures were
adopted by later console manufacturers such as Sega, Sony, and Microsoft, although not as stringent.
</item 30>

<item 31>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 31>

<item 32>
Godsmack
In 2002, Erna was asked to write and perform a song for the soundtrack to The Scorpion King. The motion picture was the third in the Mummy saga, and was a
spin-off prequel of the Mummy series. The song Godsmack wrote and performed was titled "I Stand Alone" and the song became the number 1 single at Rock Radio and
the most played Active Rock song in 2002 for 14 weeks straight. It was also used in the game Prince of Persia: Warrior Within.
</item 32>

<item 33>
Bigfoot (video game)
Bigfoot is a racing video game released in July 1990 for the Nintendo Entertainment System. It was developed by Beam Software and published by Acclaim. The game
was advertised by the legendary monster truck of the same name in the cartoon segment of the 1990 television show, "Video Power", titled "The Power Team". The
show also often used sound effects for the actions of not only Bigfoot, but others as well.
</item 33>

<item 34>
Scariest Places on Earth
Scariest Places on Earth is an American paranormal reality television series that originally aired from October 23, 2000, to October 29, 2006, on Fox Family,
and later ABC Family. The show was hosted by Linda Blair, with narration by Zelda Rubinstein. The show featured reported cases of the paranormal by detailing
the location's history, and then sending an ordinary family to visit the location in a reality TV-style vigil.
</item 34>

<item 35>
Donkey Kong
The games of the first genre are mostly single - screen platform / action puzzle types, featuring Donkey Kong as the opponent in an industrial construction
setting. Donkey Kong first made his appearance in the 1981 arcade machine called Donkey Kong, in which he faced Mario, now Nintendo's flagship character. This
game was also the first appearance of Mario, pre-dating the well - known Super Mario Bros. by four years. In 1994, the series was revived as the Donkey Kong
Country series, featuring Donkey Kong and his clan as protagonists in their native jungle setting versus a variety of anthropomorphic enemies, usually against
the Kremlings, a clan of crocodiles, and their leader King K. Rool. These are side - scrolling platform games. Titles outside these two genres have included
rhythm games (Donkey Konga), racing games (Diddy Kong Racing), and edutainment (Donkey Kong Jr. Math).
</item 35>

<item 36>
Allosaurus
A particular problem for the living animal was infection and trauma to the right foot that probably affected movement and may have also predisposed the other
foot to injury because of a change in gait. Al had an infection on the first phalanx on the third toe that was afflicted by an involucrum. The infection was
long lived, perhaps up to 6 months. Big Al Two is also known to have multiple injuries.
</item 36>

<item 37>
Super Genjin 2
, is a 1995 2D platform video game by Hudson Soft for Super Famicom. It is the sequel to "Super Bonk" in the "Bonk" series, and the only platform game in the
series never to be released outside Japan.
</item 37>

<item 38>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 38>

<item 39>
Is Genesis History?
Del Tackett, the creator of Focus on the Family's ``The Truth Project '', narrates the film. The goal of Is Genesis History? is to make`` a positive case that
the Bible is historically reliable'' through looking at the differing views of and questions concerning the origin of Earth, the universe, and man. Interviewing
thirteen creation scientists, the narrator of the film argues that Genesis does portray real historical events. Other speakers include George Grant, Paul
Nelson, Douglas Petrovich, Marcus R. Ross, Andrew A. Snelling, and Kurt Wise.
</item 39>

<item 40>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 40>

<item 41>
Groove Games
Groove Games was a Canadian developer and publisher of video game. Established in 2001, Groove Games had published more than 20 retail game titles on the PC,
Xbox, and PlayStation 2 platforms.
</item 41>

<item 42>
Xbox 360
Noire. In addition, Xbox 360 versions of cross-platform games were generally considered superior to their PS3 counterparts in 2006 and 2007, due in part to the
difficulties of programming for the PS3.
</item 42>

<item 43>
The Son of Bigfoot
The Son of Bigfoot is a Belgian and French computer - animated comedy film that was released on 11 August 2017 in several countries. It is directed by Ben
Stassen and Jeremy Degruson. Upon release, the film received positive reviews from critics and grossed $40 million worldwide against its $30 million budget.
</item 43>

<item 44>
Scorpion Swamp
Scorpion Swamp is a single-player adventuring gamebook written by Steve Jackson (the American game designer, as opposed to the series co-creator), illustrated
by Duncan Smith and originally published in 1984 by Puffin Books. It forms part of Steve Jackson and Ian Livingstone's "Fighting Fantasy" series. It is the 8th
in the series in the original Puffin series (). It was the first "Fighting Fantasy" book to be written by an author other than the co-creators of the series.
</item 44>

<item 45>
Beach Head 2000
Beach Head 2000 is a first-person shooter game developed by Digital Fusion. It was originally released by WizardWorks for Microsoft Windows and MacSoft for Mac
OS as a "value-priced" release. A loose remake of the 1983 computer game "Beach Head", it shared a similar premise, as players defend a beach against attack
utilizing a variety of weapons. A version of the game was also produced for video arcades by Tsunami Visual Technologies, available in various motion simulation
cabinets and Digital Fusion continues to sell the Windows version as a download via its website.
</item 45>

<item 46>
Nissan Fuga
The Nissan Fuga (Japanese: 日産・フーガ "Nissan Fūga") is a mid-size luxury sedan produced by Japanese automaker Nissan since October 2004. It is built on a wider,
stretched wheelbase version of the Nissan FM platform. After the Nissan Cima and Nissan President were discontinued in August 2010, the Fuga became Nissan's
flagship vehicle. In North America and Europe, the Fuga is sold as the second and third-generation Infiniti M (Q70 from 2014), where it has been the flagship of
the Infiniti luxury division of Nissan since 2006.
</item 46>

<item 47>
Caliber .50
Caliber .50 is a 1989 scrolling shooter arcade game developed by SETA Corporation. A port of the game was released for the Sega Genesis in 1991.
</item 47>

<item 48>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 48>

<item 49>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 49>

<item 50>
Nimrod Hunt
Nimrod Hunt is a science fiction novel by Charles Sheffield. The story takes place hundreds of years in the future, with humanity having extensively colonized
surrounding space, including beyond the solar system. Humans have encountered three extraterrestrial races, which although all bizarrely different in physiology
and psychology coexist peacefully. In order to defend from unknown threats beyond known space, a security company creates highly advanced robotic soldiers to
patrol the border. These go haywire and become the single greatest threat. A series of four-member teams, with a representative from each species, is dispatched
to deal with the problem. The action of the story follows one such team.
</item 50>
=== END ITEM id=2780c0a2b6dc11d8 ===
