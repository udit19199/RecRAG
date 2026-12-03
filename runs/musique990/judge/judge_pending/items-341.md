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

This file has 6 items.

=== ITEM id=83c23be64d96edad ===
Gold sentences and facts:
Sentence 0: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia. The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
  Fact 0.0: Belgrade is also known as Belgrade with Boris Malagurski.
  Fact 0.1: Belgrade is a 2013 Serbian documentary film.
  Fact 0.2: Belgrade was directed by Boris Malagurski.
  Fact 0.3: Belgrade is about Belgrade, the capital of Serbia.
  Fact 0.4: Belgrade had its world premiere on 19 October 2013.
  Fact 0.5: The world premiere of Belgrade was at Sava Centar in Belgrade.
  Fact 0.6: Belgrade was aired on Radio Television Serbia on 20 October 2014.
Sentence 1: Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations (Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
  Fact 1.0: The Federal Republic of Yugoslavia was formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia.
  Fact 1.1: The Federal Republic of Yugoslavia existed from 1992 to 2002.
  Fact 1.2: Due to a UN ban, the Federal Republic of Yugoslavia was allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics.
  Fact 1.3: The Federal Republic of Yugoslavia was not allowed to compete at the 1994 Winter Olympics.
  Fact 1.4: Croatia and Slovenia began to compete as independent teams at the Olympics starting at the 1992 Winter Games.
  Fact 1.5: Bosnia and Herzegovina began to compete as an independent team at the 1992 Summer Games.
  Fact 1.6: As of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently.
  Fact 1.7: Kosovo, a former autonomous province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
Sentence 2: Dr. Petar Trifunović (31 August 1910, Dubrovnik – 8 December 1980, Belgrade) was an International Grandmaster and five-times Yugoslav Champion of chess.
  Fact 2.0: Petar Trifunović was born on 31 August 1910 in Dubrovnik.
  Fact 2.1: Petar Trifunović died on 8 December 1980 in Belgrade.
  Fact 2.2: Petar Trifunović was an International Grandmaster of chess.
  Fact 2.3: Petar Trifunović was five-times Yugoslav Champion of chess.
Sentence 3: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 3.0: Serbian is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 3.1: Serbian is the official language of Serbia.
  Fact 3.2: Serbian is co-official in the territory of Kosovo.
  Fact 3.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 3.4: Serbian is a recognized minority language in Montenegro.
  Fact 3.5: In Montenegro, Serbian is spoken by the relative majority of the population.
  Fact 3.6: Serbian is a recognized minority language in Croatia.
  Fact 3.7: Serbian is a recognized minority language in North Macedonia.
  Fact 3.8: Serbian is a recognized minority language in Romania.
  Fact 3.9: Serbian is a recognized minority language in Hungary.
  Fact 3.10: Serbian is a recognized minority language in Slovakia.
  Fact 3.11: Serbian is a recognized minority language in the Czech Republic.

Retrieved items:
<item 1>
Aleksandar Petrović (film director)
In 1967 Petrović was a member of the jury at the 17th Berlin International Film Festival.
</item 1>

<item 2>
Moldova at the 1996 Summer Olympics
Moldova competed in the Summer Olympic Games as an independent nation for the first time at the 1996 Summer Olympics in Atlanta, United States. Previously,
Moldovan athletes competed for the Unified Team at the 1992 Winter Olympics.
</item 2>

<item 3>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 3>

<item 4>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 4>

<item 5>
Aleksandar Petrović (film director)
Aleksandar "Saša" Petrović (14 January 1929 – 20 August 1994) was a French-born acclaimed Serbian and Yugoslav film director who was one of the leading European
directors in the 1960s and one of the major figures of the Yugoslav Black Wave. Two of his films were nominated for the Academy Award for Best Foreign Language
Film: "Three" in 1966 and "I Even Met Happy Gypsies" ("Feather Gatherers") in 1967. The latter (original title "Skupljaci perja") was the first movie that
presented the existence of Gypsies in society and everyday life; it was also the first full-feature film where Gypsies spoke their own language, Roma. Most
roles were interpreted by real Gypsies; this was their movie. "As a child, I observed them and saw in these people faith and irrationality," said Petrović "I
Even Met Happy Gypsies" won the FIPRESCI Prize and the Grand Prize of the Jury at the Cannes Film Festival; it also received a nomination for a Golden Globe.
</item 5>

<item 6>
Josip Broz Tito
Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 –
the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern
Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a
massive celebration.
</item 6>

<item 7>
Albania at the Olympics
Albania first participated at the Summer Olympic Games in 1972. They missed the next four games, two of them due to the 1980 and 1984 boycotts, but returned for
the 1992 games in Barcelona. They have appeared in all games since then. They made their Winter Olympic Games debut in 2006. Albania normally competes in events
that include swimming, athletics, weightlifting, shooting and wrestling. The country has not yet won an Olympic medal, and along with Bosnia and Herzegovina, it
is the only European non-microstate without an Olympic medal. They have been represented by the Albanian National Olympic Committee since 1972.
</item 7>

<item 8>
Petar Trifunović
Dr. Petar Trifunović (31 August 1910, Dubrovnik – 8 December 1980, Belgrade) was an International Grandmaster and five-times Yugoslav Champion of chess.
</item 8>

<item 9>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 9>

<item 10>
Yugoslavia at the Olympics
Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to
compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations
(Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer
Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous
province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
</item 10>
=== END ITEM id=83c23be64d96edad ===

=== ITEM id=055c7528ea49016b ===
Gold sentences and facts:
Sentence 0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 0.0: The Nintendo Entertainment System (NES) is an 8-bit home video game console.
  Fact 0.1: The NES was developed and manufactured by Nintendo.
  Fact 0.2: The NES was initially released in Japan as the Family Computer (also known as Famicom, abbreviated FC) on July 15, 1983.
  Fact 0.3: The NES was later released in North America during 1985.
  Fact 0.4: The NES was later released in Europe during 1986.
  Fact 0.5: The NES was released in Australia in 1987.
  Fact 0.6: In South Korea, the NES was known as the Hyundai Comboy.
  Fact 0.7: In South Korea, the Hyundai Comboy was distributed by SK Hynix, which was then known as Hyundai Electronics.
  Fact 0.8: The NES was succeeded by the Super Nintendo Entertainment System.
Sentence 1: Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
  Fact 1.0: Drac's Night Out is the title of an unreleased video game.
  Fact 1.1: Drac's Night Out was developed by Mark Lesser and Rex Bradford of Microsmiths.
  Fact 1.2: Drac's Night Out was produced for the Nintendo Entertainment System.
  Fact 1.3: The Drac's Night Out game featured the sponsorship of the Reebok Pump shoe.
Sentence 2: To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on 16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
  Fact 2.0: NEC Home Electronics launched the PC Engine in 1987 to compete with the popular Family Computer in Japan.
  Fact 2.1: Sega Enterprises followed suit with the Mega Drive in 1988.
  Fact 2.2: The PC Engine and the Mega Drive were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis, respectively.
  Fact 2.3: Both the PC Engine and the Mega Drive were built on 16-bit architectures.
  Fact 2.4: Both the PC Engine and the Mega Drive offered improved graphics and sound over the 8-bit NES.
  Fact 2.5: It took several years for Sega's system to become successful.
  Fact 2.6: Nintendo executives were in no rush to design a new system.
  Fact 2.7: Nintendo executives reconsidered when they began to see their dominance in the market slipping.

Retrieved items:
<item 1>
Drac's Night Out
Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo
Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
</item 1>

<item 2>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 2>

<item 3>
Genesis Motor
Genesis Motors is the luxury vehicle division of the South Korean vehicle manufacturer Hyundai Motor Group. Initially envisioned along with the plan for
Hyundai's new luxury sedan Hyundai Genesis in 2004, the Genesis brand was officially announced as a standalone marque on 4 November 2015.
</item 3>

<item 4>
Chakan: The Forever Man
Chakan: The Forever Man is a Sega Mega Drive/Genesis and Game Gear video game published by Sega of America during December 8, 1992. The game featured an
uncommonly dark premise for the time of its release, which saw the home console market flooded with licensed platformers based on family-friendly media.
</item 4>

<item 5>
Sega Genesis
The Sega Genesis, known as the Mega Drive in regions outside of North America, is a 16 - bit home video game console developed and sold by Sega. The Genesis was
Sega's third console and the successor to the Master System. Sega released the console as the Mega Drive in Japan in 1988, followed by North America as the
Genesis in 1989. In 1990, the console was distributed as the Mega Drive by Virgin Mastertronic in Europe, Ozisoft in Australasia, and Tectoy in Brazil. In South
Korea, the systems were distributed by Samsung as the Super Gam * Boy and later the Super Aladdin Boy.
</item 5>

<item 6>
Is Genesis History?
Del Tackett, the creator of Focus on the Family's ``The Truth Project '', narrates the film. The goal of Is Genesis History? is to make`` a positive case that
the Bible is historically reliable'' through looking at the differing views of and questions concerning the origin of Earth, the universe, and man. Interviewing
thirteen creation scientists, the narrator of the film argues that Genesis does portray real historical events. Other speakers include George Grant, Paul
Nelson, Douglas Petrovich, Marcus R. Ross, Andrew A. Snelling, and Kurt Wise.
</item 6>

<item 7>
Super Genjin 2
, is a 1995 2D platform video game by Hudson Soft for Super Famicom. It is the sequel to "Super Bonk" in the "Bonk" series, and the only platform game in the
series never to be released outside Japan.
</item 7>

<item 8>
Xbox 360
Noire. In addition, Xbox 360 versions of cross-platform games were generally considered superior to their PS3 counterparts in 2006 and 2007, due in part to the
difficulties of programming for the PS3.
</item 8>

<item 9>
Nintendo Entertainment System
Nintendo was not as restrictive as Sega, which did not permit third-party publishing until Mediagenic in late summer 1988. Nintendo's intention, however, was to
reserve a large part of NES game revenue for itself. Nintendo required that they be the sole manufacturer of all cartridges, and that the publisher had to pay
in full before the cartridges for that game be produced. Cartridges could not be returned to Nintendo, so publishers assumed all the risk. As a result, some
publishers lost more money due to distress sales of remaining inventory at the end of the NES era than they ever earned in profits from sales of the games.
Because Nintendo controlled the production of all cartridges, it was able to enforce strict rules on its third-party developers, which were required to sign a
contract by Nintendo that would obligate these parties to develop exclusively for the system, order at least 10,000 cartridges, and only make five games per
year. A 1988 shortage of DRAM and ROM chips also reportedly caused Nintendo to only permit 25% of publishers' requests for cartridges. This was an average
figure, with some publishers receiving much higher amounts and others almost none.
</item 9>

<item 10>
Super Gem Fighter Mini Mix
Super Gem Fighter Mini Mix, released in Japan as , is a Japanese children's fighting video game released by Capcom in 1997 for the CPS II arcade system. It was
ported to the PlayStation (which retained the "Pocket Fighter" title for its American and European release), Sega Saturn, and WonderSwan (in Japan only), as
well as PlayStation 2 as a part of the "SFA"-themed compilation title, "Street Fighter Alpha Anthology".
</item 10>

<item 11>
Dracula Unleashed
Dracula Unleashed is a 1993 video game created by ICOM Simulations and published by Viacom New Media for the Sega CD, Apple Macintosh and DOS platforms.
</item 11>

<item 12>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 12>

<item 13>
Xbox 360
The Xbox 360's advantage over its competitors was due to the release of high profile titles from both first party and third party developers. The 2007 Game
Critics Awards honored the platform with 38 nominations and 12 wins – more than any other platform. By March 2008, the Xbox 360 had reached a software attach
rate of 7.5 games per console in the US; the rate was 7.0 in Europe, while its competitors were 3.8 (PS3) and 3.5 (Wii), according to Microsoft. At the 2008
Game Developers Conference, Microsoft announced that it expected over 1,000 games available for Xbox 360 by the end of the year. As well as enjoying exclusives
such as additions to the Halo franchise and Gears of War, the Xbox 360 has managed to gain a simultaneous release of titles that were initially planned to be
PS3 exclusives, including Devil May Cry, Ace Combat, Virtua Fighter, Grand Theft Auto IV, Final Fantasy XIII, Tekken 6, Metal Gear Solid : Rising, and L.A.
Noire.
</item 13>

<item 14>
Caesars Palace 2000
Caesars Palace 2000 is a gambling simulation video game developed by Runecraft and published by Interplay Entertainment. It was released in North America and
Europe in June 2000 for the PlayStation, Dreamcast and Microsoft Windows' PCs. It is named after the famous Caesars Palace luxury hotel and casino on the Las
Vegas Strip in Las Vegas, Nevada.
</item 14>

<item 15>
Philips CD-i
Philips at first marketed CD-i as a family entertainment product, and avoided mentioning video games to not compete against game consoles. Early software
releases focused heavily on educational, music, and self-improvement titles, with only a few games, many of them adaptations of board games such as Connect
Four. However, the system was handily beaten in the market for multimedia devices by cheap low-end PCs, and the games were the best-selling software. By 1993
Philips encouraged MS-DOS and console developers to create games, introduced a $250 peripheral with more memory and support for full-motion video, and added to
new consoles a second controller port for multiplayer games.The attempts to develop a foothold in the games market were unsuccessful, as the system was designed
strictly as a multimedia player and thus was under-powered compared to other gaming platforms on the market in most respects. Earlier CD-i games included
entries in popular Nintendo franchises, although those games were not developed by Nintendo. Specifically, a Mario game (titled Hotel Mario), and three Legend
of Zelda games were released: Zelda: The Wand of Gamelon, Link: The Faces of Evil and Zelda's Adventure.
</item 15>

<item 16>
Die Hard Trilogy 2: Viva Las Vegas
Die Hard Trilogy 2: Viva Las Vegas is a video game developed by n-Space and published by Fox Interactive for Microsoft Windows and PlayStation in 2000. It is a
sequel to "Die Hard Trilogy", which was based on the "Die Hard" series of action movies. Like its predecessor, the game features three distinct genres; a
third-person shooter, a light gun game, and an action driving game. However, unlike "Die Hard Trilogy", which featured three separate storylines based on the
first three "Die Hard" films, "Die Hard Trilogy 2" features a single original storyline that alternates between the three genres throughout the levels.
</item 16>

<item 17>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 17>

<item 18>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 18>

<item 19>
Celeste (video game)
Noel Berry (Skytorn) and Matt Thorson (TowerFall) created a prototype of Celeste in four days during a game jam, now named Celeste Classic. The result was a
difficult platformer with 30 levels for the Pico-8 fantasy video game console designed for speedrunning and precision reflexes. Kill Screen noted that the game
was a departure from Thorson's TowerFall, and had more in common with the game mechanics of his older games and Super Mario Maker work. The developers also took
inspiration from difficult, Super Nintendo-era platformers. Berry and Thorson developed the game into a standalone release with over 200 rooms spread between
eight chapters. They livestreamed parts of their development process on Twitch. The game was also demoed at the 2016 PAX West Indie Megabooth. Celeste released
on Nintendo Switch, PlayStation 4, Xbox One, Windows, Linux and macOS on January 25, 2018. The original Pico-8 prototype is included in the game as an
unlockable minigame. The game will eventually receive a limited collector's edition.
</item 19>

<item 20>
Sonic the Hedgehog (1991 video game)
Sonic the Hedgehog is a platform video game developed by Sonic Team and published by Sega for the Sega Genesis console. The game was first released in North
America in June 1991, and in PAL regions and Japan the following month. The game features an anthropomorphic hedgehog named Sonic in a quest to defeat Doctor
Robotnik, a scientist who has imprisoned animals in robots and stolen the magical Chaos Emeralds. Sonic the Hedgehog's gameplay involves collecting rings as a
form of health and a simple control scheme, with jumping and attacking controlled by a single button.
</item 20>
=== END ITEM id=055c7528ea49016b ===

=== ITEM id=850e508c45c237ea ===
Gold sentences and facts:
Sentence 0: Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup 1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final 27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
  Fact 0.0: On 5 November 1887 at Wellington Road, home team Aston Villa won 4-0 in the FA Cup 2nd Round
  Fact 0.1: On 23 March 1901 at Muntz Street, home team Small Heath drew 0-0 in the FA Cup Quarter Final
  Fact 0.2: On 27 March 1901 at Villa Park, home team Aston Villa won 1-0 in the FA Cup Quarter Final replay
  Fact 0.3: On 23 May 1963 at St Andrew's, home team Birmingham City won 3-1 in the League Cup Final 1st leg, attended by 31,850
  Fact 0.4: On 27 May 1963 at Villa Park, home team Aston Villa drew 0-0 in the League Cup Final 2nd leg, attended by 37,921
  Fact 0.5: On 27 September 1988 at St Andrew's, home team Birmingham City lost 0-2 in the League Cup 2nd Round 1st leg
  Fact 0.6: On 12 October 1988 at Villa Park, home team Aston Villa won 5-0 in the League Cup 2nd Round 2nd leg
  Fact 0.7: On 9 November 1988 at Villa Park, home team Aston Villa won 6-0 in the Full Members Cup 1st Round, attended by 8,324
  Fact 0.8: On 21 September 1993 at St Andrew's, home team Birmingham City lost 0-1 in the League Cup 2nd Round 1st leg, attended by 27,815
  Fact 0.9: On 6 October 1993 at Villa Park, home team Aston Villa won 1-0 in the League Cup 2nd Round 2nd leg, attended by 35,856
  Fact 0.10: On 1 December 2010 at St Andrew's, home team Birmingham City won 2-1 in the League Cup Quarter Final, attended by 27,679
  Fact 0.11: On 22 September 2015 at Villa Park, home team Aston Villa won 1-0 in the League Cup 3rd Round, attended by 34,442
Sentence 1: Born in Kenilworth, Warwickshire, Hollis deputised as Small Heath's goalkeeper for England international Chris Charsley, an amateur whose career in the Birmingham City Police entailed his frequent absence from footballing duties. He made 49 appearances in all senior competitions, including 17 in Small Heath's last season in the Football Alliance and 31 in their first two seasons in the Football League. In 1894, Hollis's amateur status was reinstated and he joined Bournbrook F.C., retiring from the game in 1897.
  Fact 1.0: Hollis was born in Kenilworth, Warwickshire
  Fact 1.1: Hollis deputised as Small Heath's goalkeeper for England international Chris Charsley
  Fact 1.2: Chris Charsley was an amateur whose career in the Birmingham City Police entailed frequent absence from footballing duties
  Fact 1.3: Hollis made 49 appearances in all senior competitions
  Fact 1.4: Hollis made 17 appearances in Small Heath's last season in the Football Alliance
  Fact 1.5: Hollis made 31 appearances in Small Heath's first two seasons in the Football League
  Fact 1.6: In 1894, Hollis's amateur status was reinstated
  Fact 1.7: In 1894, Hollis joined Bournbrook F.C.
  Fact 1.8: Hollis retired from the game in 1897
Sentence 2: The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened a silversmith's business after his retirement from the game.
  Fact 2.0: The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final
  Fact 2.1: The Trophy was never recovered despite a £10 reward
  Fact 2.2: According to the Police, the Trophy was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning
  Fact 2.3: Cash from a drawer was taken along with the Trophy
  Fact 2.4: The cup was replaced by a copy of the original
  Fact 2.5: The copy was made by Howard Vaughton, the former Aston Villa player and England international
  Fact 2.6: Howard Vaughton had opened a silversmith's business after his retirement from the game

Retrieved items:
<item 1>
1894–95 FA Cup
The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered
despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash
from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened
a silversmith's business after his retirement from the game.
</item 1>

<item 2>
George Hollis (footballer)
Born in Kenilworth, Warwickshire, Hollis deputised as Small Heath's goalkeeper for England international Chris Charsley, an amateur whose career in the
Birmingham City Police entailed his frequent absence from footballing duties. He made 49 appearances in all senior competitions, including 17 in Small Heath's
last season in the Football Alliance and 31 in their first two seasons in the Football League. In 1894, Hollis's amateur status was reinstated and he joined
Bournbrook F.C., retiring from the game in 1897.
</item 2>

<item 3>
1914 FA Cup Final
The 1914 FA Cup Final was a football match between Burnley and Liverpool on 25 April 1914 at Crystal Palace, London. It was the final match of the 1913–14 FA
Cup, the 43rd season of the country's primary cup competition, the Football Association Challenge Cup, better known as the FA Cup. Both teams were appearing in
their first final.
</item 3>

<item 4>
1976 FA Cup Final
United had finished third in the First Division that season, and were strong favourites, while unfancied Southampton had finished sixth in the Second Division.
In one of the biggest shocks in the history of the final, Southampton won 1 -- 0 through an 83rd - minute goal from Bobby Stokes. It was the first time
Southampton won a major trophy.
</item 4>

<item 5>
1872 FA Cup Final
The 1872 FA Cup Final was a football match between Wanderers and Royal Engineers on 16 March 1872 at Kennington Oval in London. It was the final of the first
staging of the Football Association Challenge Cup (known in the modern era as the FA Cup), which became the primary cup competition in English football and the
oldest football competition in the world. Fifteen teams entered the competition in its first season and, due to the rules in place at the time, Wanderers
reached the final having won only one match in the four preceding rounds. In the semi-finals, they drew with the Scottish club Queen's Park, but reached the
final when the Scots withdrew from the competition as they could not afford to return to London for a replay.
</item 5>

<item 6>
1923 FA Cup Final
The 1923 FA Cup Final was an association football match between Bolton Wanderers and West Ham United on 28 April 1923 at the original Wembley Stadium in London.
The showpiece match of English football's primary cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the first
football match to be played at Wembley Stadium. King George V was in attendance to present the trophy to the winning team.
</item 6>

<item 7>
Second City derby
815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final
27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
</item 7>

<item 8>
1959 FA Cup Final
1959 FA Cup Final Event 1958 -- 59 FA Cup Nottingham Forest Luton Town Date 2 May 1959 Venue Wembley Stadium, London Referee Jack Clough (Bolton) Attendance
100,000 ← 1958 1960 →
</item 8>

<item 9>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 9>

<item 10>
Second City derby
Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small
Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League
Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League
Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup
1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,
</item 10>
=== END ITEM id=850e508c45c237ea ===

=== ITEM id=315c38497896b6cb ===
Gold sentences and facts:
Sentence 0: The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s, and used by the Chinese National Revolutionary Army. The ZH-29 is one of the first successful self-loading rifles in service.
  Fact 0.0: The ZH-29 was a semi-automatic rifle.
  Fact 0.1: The ZH-29 was developed in Czechoslovakia during the late 1920s.
  Fact 0.2: The ZH-29 was used by the Chinese National Revolutionary Army.
  Fact 0.3: The ZH-29 is one of the first successful self-loading rifles in service.
Sentence 1: In the American Old West, policing was often of very poor quality.[citation needed] The Army often provided some policing alongside poorly resourced sheriffs and temporarily organized posses.[citation needed] Public organizations were supplemented by private contractors, notably the Pinkerton National Detective Agency, which was hired by individuals, businessmen, local governments and the federal government. At its height, the Pinkerton Agency's numbers exceeded those of the United States Army.[citation needed]
  Fact 1.0: In the American Old West, policing was often of very poor quality.
  Fact 1.1: The Army often provided some policing alongside poorly resourced sheriffs.
  Fact 1.2: The Army also worked with temporarily organized posses.
  Fact 1.3: Public organizations in the American Old West were supplemented by private contractors.
  Fact 1.4: The Pinkerton National Detective Agency was a notable private contractor in the American Old West.
  Fact 1.5: The Pinkerton Agency was hired by individuals, businessmen, local governments, and the federal government.
  Fact 1.6: At its height, the Pinkerton Agency's numbers exceeded those of the United States Army.
Sentence 2: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 2.0: In 1968, Tito offered Czechoslovak leader Alexander Dubcek to fly to Prague on three hours notice if Dubcek needed help facing down the Soviets.
  Fact 2.1: In April 1969, Tito removed generals Ivan Gosnjak and Rade Hamovic in the aftermath of the invasion of Czechoslovakia.
  Fact 2.2: Tito removed those generals due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
Sentence 3: Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments. For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala under Kjell Eugenio Laugerud García.
  Fact 3.0: Because of its neutrality, Yugoslavia was often rare among Communist countries in having diplomatic relations with right-wing, anti-Communist governments.
  Fact 3.1: Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay.
  Fact 3.2: One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet.
  Fact 3.3: Yugoslavia was one of many countries that severed diplomatic relations with Chile after Salvador Allende was overthrown.
  Fact 3.4: Yugoslavia provided military aid and arms supplies to staunchly anti-Communist regimes.
  Fact 3.5: One such regime was Guatemala under Kjell Eugenio Laugerud Garcia.

Retrieved items:
<item 1>
ZH-29
The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s, and used by the Chinese National Revolutionary Army. The ZH-29 is one of
the first successful self-loading rifles in service.
</item 1>

<item 2>
Korean War
In contrast, the ROK Army defenders were relatively unprepared and ill-equipped. In South to the Naktong, North to the Yalu (1961), R.E. Appleman reports the
ROK forces' low combat readiness as of 25 June 1950. The ROK Army had 98,000 soldiers (65,000 combat, 33,000 support), no tanks (they had been requested from
the U.S. military, but requests were denied), and a 22-piece air force comprising 12 liaison-type and 10 AT6 advanced-trainer airplanes. There were no large
foreign military garrisons in Korea at the time of the invasion, but there were large U.S. garrisons and air forces in Japan.
</item 2>

<item 3>
Qing dynasty
Early during the Taiping Rebellion, Qing forces suffered a series of disastrous defeats culminating in the loss of the regional capital city of Nanjing in 1853.
Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands. In desperation the Qing court
ordered a Chinese official, Zeng Guofan, to organize regional and village militias into an emergency army called tuanlian. Zeng Guofan's strategy was to rely on
local gentry to raise a new type of military organization from those provinces that the Taiping rebels directly threatened. This new force became known as the
Xiang Army, named after the Hunan region where it was raised. The Xiang Army was a hybrid of local militia and a standing army. It was given professional
training, but was paid for out of regional coffers and funds its commanders — mostly members of the Chinese gentry — could muster. The Xiang Army and its
successor, the Huai Army, created by Zeng Guofan's colleague and mentee Li Hongzhang, were collectively called the "Yong Ying" (Brave Camp).
</item 3>

<item 4>
Police
In the American Old West, policing was often of very poor quality.[citation needed] The Army often provided some policing alongside poorly resourced sheriffs
and temporarily organized posses.[citation needed] Public organizations were supplemented by private contractors, notably the Pinkerton National Detective
Agency, which was hired by individuals, businessmen, local governments and the federal government. At its height, the Pinkerton Agency's numbers exceeded those
of the United States Army.[citation needed]
</item 4>

<item 5>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 5>

<item 6>
Pacific War
By April 1945, China had already been at war with Japan for more than seven years. Both nations were exhausted by years of battles, bombings and blockades.
After Japanese victories in Operation Ichi-Go, Japan were losing the battle in Burma and facing constant attacks from Chinese Nationalists forces and Communist
guerrillas in the country side. The Japanese army began preparations for the Battle of West Hunan in March 1945. Japanese mobilized 34th, 47th, 64th, 68th and
116th Divisions, as well as the 86th Independent Brigade, for a total of 80,000 men to seize Chinese airfields and secure railroads in West Hunan by early
April. In response, the Chinese National Military Council dispatched the 4th Front Army and the 10th and 27th Army Groups with He Yingqin as commander-in-chief.
At the same time, it airlifted the entire Chinese New 6th Corps, an American-equipped corps and veterans of the Burma Expeditionary Force, from Kunming to
Zhijiang. Chinese forces totaled 110,000 men in 20 divisions.
</item 6>

<item 7>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 7>

<item 8>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 8>

<item 9>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 9>

<item 10>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 10>
=== END ITEM id=315c38497896b6cb ===

=== ITEM id=bcb9c81015a9704c ===
Gold sentences and facts:
Sentence 0: The Punishment of Tythus is a mythological painting by Titian dating to 1549 and now in the Museo del Prado. It shows the punishment of the giant Tityos from Greek mythology.
  Fact 0.0: The Punishment of Tythus is a mythological painting by Titian.
  Fact 0.1: The Punishment of Tythus dates to 1549.
  Fact 0.2: The Punishment of Tythus is now in the Museo del Prado.
  Fact 0.3: The Punishment of Tythus shows the punishment of the giant Tityos from Greek mythology.
Sentence 1: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 1.0: The Martyrdom of Saint Lawrence is a 1558 painting by Titian.
  Fact 1.1: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 1.2: The Martyrdom of Saint Lawrence impressed Philip II of Spain.
  Fact 1.3: Philip II of Spain commissioned a second version of The Martyrdom of Saint Lawrence in 1567.
  Fact 1.4: The second version of The Martyrdom of Saint Lawrence was commissioned for the basilica at El Escorial.
Sentence 2: Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a return train ticket to Venice.[citation needed]
  Fact 2.0: Pope Pius XII died on 9 October 1958.
  Fact 2.1: Following Pope Pius XII's death, Roncalli watched the live funeral on his last full day in Venice, 11 October.
  Fact 2.2: Roncalli's journal was specifically concerned with the funeral.
  Fact 2.3: Roncalli's journal was specifically concerned with the abused state of the late pontiff's corpse.
  Fact 2.4: Roncalli left Venice for the conclave in Rome well aware that he was papabile.
  Fact 2.5: Roncalli was elected after eleven ballots at the conclave.
  Fact 2.6: Roncalli was elected to succeed the late Pius XII.
  Fact 2.7: Roncalli's election came as no surprise to him.
  Fact 2.8: Roncalli had arrived at the Vatican with a return train ticket to Venice.

Retrieved items:
<item 1>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 1>

<item 2>
Ronald Ryan
Ronald Joseph Ryan (21 February 1925 -- 3 February 1967) was the last person to be legally executed in Australia. Ryan was found guilty of shooting and killing
warder George Hodson during an escape from Pentridge Prison, Victoria, in 1965. Ryan's hanging was met with some of the largest public protests in the history
of Australia and led to the end of capital punishment. The death penalty was abolished in 1985.
</item 2>

<item 3>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 3>

<item 4>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 4>

<item 5>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 5>

<item 6>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 6>

<item 7>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 7>

<item 8>
Punishment of the Sons of Corah
The Punishment of the Sons of Corah or Punishment of the Rebels is a fresco by the Italian Renaissance painter Sandro Botticelli, executed in 1480–1482 in the
Sistine Chapel, Rome.
</item 8>

<item 9>
The Punishment of Tythus
The Punishment of Tythus is a mythological painting by Titian dating to 1549 and now in the Museo del Prado. It shows the punishment of the giant Tityos from
Greek mythology.
</item 9>

<item 10>
Thomas Trantino
Thomas Trantino (born February 11, 1938) is an American convicted murderer who was sentenced to life in prison for the execution style shooting deaths in 1963
of two police officers in Lodi, New Jersey. He was sentenced to death by electrocution, which was commuted to life in prison after the death penalty was
abolished in the 1970s. This began a long battle for parole, which continued until his release from prison in 2002.
</item 10>
=== END ITEM id=bcb9c81015a9704c ===

=== ITEM id=65daee481563f363 ===
Gold sentences and facts:
Sentence 0: Donald Paul Werner (born March 8, 1953 in Appleton, Wisconsin) is a retired Major League Baseball catcher. He played during seven seasons at the major league level, playing for the Cincinnati Reds and Texas Rangers (baseball). In 1978, the Reds starting catcher, Johnny Bench, sat out 20 plus games with an injury which gave Don a starting role. On June 16 of the same year he caught the only no-hitter of Hall of Famer Tom Seaver's career. He was drafted by the Reds in the 5th round of the amateur draft. Werner played his first professional season with their Rookie League Gulf Coast Reds in 1971, and his last with Texas' Triple-A club, the Oklahoma RedHawks in .
  Fact 0.0: Donald Paul Werner was born on March 8, 1953 in Appleton, Wisconsin.
  Fact 0.1: Donald Paul Werner is a retired Major League Baseball catcher.
  Fact 0.2: Donald Paul Werner played seven seasons at the major league level.
  Fact 0.3: Donald Paul Werner played for the Cincinnati Reds and Texas Rangers.
  Fact 0.4: In 1978, Reds starting catcher Johnny Bench sat out 20 plus games with an injury, which gave Donald Paul Werner a starting role.
  Fact 0.5: On June 16, 1978, Donald Paul Werner caught the only no-hitter of Hall of Famer Tom Seaver's career.
  Fact 0.6: The Reds drafted Donald Paul Werner in the 5th round of the amateur draft.
  Fact 0.7: Donald Paul Werner played his first professional season with the Rookie League Gulf Coast Reds in 1971.
  Fact 0.8: Donald Paul Werner played his last professional season with Texas' Triple-A club, the Oklahoma RedHawks, in a year the source does not state.
Sentence 1: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 1.0: John C. Petersen was born November 2, 1842 and died July 10, 1887.
  Fact 1.1: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 1.2: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 1.3: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 1.4: John C. Petersen was re-elected the next year as a "Greenback Democrat".
  Fact 1.5: John C. Petersen was opposed by a Democrat in that re-election.
Sentence 2: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 2.0: Pulaski High School is a public high school in Pulaski, Wisconsin.
  Fact 2.1: Pulaski High School is in Brown County, Wisconsin.
  Fact 2.2: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 2.3: Pulaski High School serves students in grades 9 through 12.
  Fact 2.4: Pulaski High School's mascot is the Red Raider.
Sentence 3: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 3.0: Quinn was born in Green Bay, Wisconsin.
  Fact 3.1: Quinn was a realtor.
  Fact 3.2: Quinn served on the Green Bay Common Council.
  Fact 3.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 3.4: Quinn served on the local Board of Education.
  Fact 3.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 3.6: Quinn was a Republican.

Retrieved items:
<item 1>
George W. Childs Recreation Site
The George W. Childs Recreation Site is a former Pennsylvania state park that is the site of a number of cascade waterfalls along Dingmans Creek; it has been
part of the Delaware Water Gap National Recreation Area since 1983. It is located in Dingmans Ferry in Delaware Township, Pike County, Pennsylvania and is named
for the late newspaper publisher George William Childs, whose widow deeded the land to the Commonwealth of Pennsylvania in 1912. The site contains three main
waterfalls: Factory Falls, Fulmer Falls and Deer Leap Falls and is a few miles upstream from Dingmans Falls and Silverthread Falls.
</item 1>

<item 2>
John C. Petersen
John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State
Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed
by a Democrat).
</item 2>

<item 3>
John Wehner
John Wehner Utility player Born: (1967 - 06 - 29) June 29, 1967 (age 50) Pittsburgh, Pennsylvania Batted: Right Threw: Right MLB debut July 17, 1991, for the
Pittsburgh Pirates Last MLB appearance July 27, 2001, for the Pittsburgh Pirates MLB statistics Batting average. 249 Home runs Runs batted in 54 Teams
Pittsburgh Pirates (1991 -- 1996) Florida Marlins (1997 -- 1998) Pittsburgh Pirates (1999 -- 2001) Career highlights and awards World Series Championship (1997)
Hit the final home run and recorded the final out in Three Rivers Stadium MLB record 99 consecutive games without an error at 3rd base
</item 3>

<item 4>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 4>

<item 5>
Don Hassler
Don Hassler (June 6, 1929 – August 20, 2013) was an American composer, musician, and A&R representative. He is known for his membership and performances in jazz
bands and symphonic orchestras, in which he played the saxophone and bassoon. He also served in military bands for seventeen years, including as the commander
of the 63rd Infantry Division Band.
</item 5>

<item 6>
Ivo Werner
Ivo Werner (born 19 August 1960) is a former professional tennis player originally from Czechoslovakia who competed for both his native country as well as West
Germany. Werner, who is now a tennis coach, immigrated to West Germany in 1982 and got citizenship two years later.
</item 6>

<item 7>
John Trumbull Birthplace
The John Trumbull Birthplace, also known as the Governor Jonathan Trumbull House, is a historic house museum on the Lebanon Green in Lebanon, Connecticut. Built
in 1735 by Joseph Trumbull as a wedding present for his son Jonathan (1710-1785), the house was a center of political and military strategy during the American
Revolutionary War, when Jonathan Trumbull was Governor of Connecticut. It was also the birthplace of John Trumbull (1756-1843), an artist known for his
depictions of the war and its people. The house was designated a National Historic Landmark in 1965.
</item 7>

<item 8>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 8>

<item 9>
Leroy M. Zimmerman
Leroy M. Zimmerman (December 27, 1932 – December 6, 2002), was a Republican member of the Pennsylvania House of Representatives.
</item 9>

<item 10>
Wedington Woods, Arkansas
Wedington Woods is an unincorporated community in Litteral Township, Washington County, Arkansas, United States. It is located west of Fayetteville, north of
Wedington Drive. A small grass airport exists named Wedington Woods Airport.
</item 10>

<item 11>
Weston, Dunn County, Wisconsin
Weston is a town in Dunn County, Wisconsin, United States. The population was 630 at the 2000 census. The unincorporated communities of Comfort and Weston are
located in the town. The unincorporated community of Hatchville is also located partially in the town.
</item 11>

<item 12>
Capitan, New Mexico
Capitan is a village in Lincoln County, New Mexico, United States, located north of the Lincoln National Forest between the Capitan and Sacramento Mountains at
an elevation of 6,530 feet (1,990 m). The population was 1,443 at the 2000 census. Capitan was founded in the 1890s and incorporated in 1941.
</item 12>

<item 13>
Don Werner
Donald Paul Werner (born March 8, 1953 in Appleton, Wisconsin) is a retired Major League Baseball catcher. He played during seven seasons at the major league
level, playing for the Cincinnati Reds and Texas Rangers (baseball). In 1978, the Reds starting catcher, Johnny Bench, sat out 20 plus games with an injury
which gave Don a starting role. On June 16 of the same year he caught the only no-hitter of Hall of Famer Tom Seaver's career. He was drafted by the Reds in the
5th round of the amateur draft. Werner played his first professional season with their Rookie League Gulf Coast Reds in 1971, and his last with Texas' Triple-A
club, the Oklahoma RedHawks in .
</item 13>

<item 14>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 14>

<item 15>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 15>

<item 16>
Weldon, California
Weldon is a census-designated place (CDP) in Kern County, California, United States. It sits at the southeast tip of Lake Isabella. Weldon is located
east-southeast of Wofford Heights, at an elevation of . The population was 2,642 at the 2010 census, up from 2,387 at the 2000 census.
</item 16>

<item 17>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 17>

<item 18>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 18>

<item 19>
Horicon, New York
Horicon is a town in Warren County, New York, United States. It is part of the Glens Falls Metropolitan Statistical Area. Horicon's population was 1,389 at the
2010 census.
</item 19>

<item 20>
Reuss-Ebersdorf
Following the death of Count Heinrich X of Reuss-Lobenstein in 1671, Reuss-Lobenstein was ruled jointly by his three sons Heinrich III, Heinrich VIII and
Heinrich X. In 1678 Reuss-Lobenstein was partitioned with Heinrich III remaining Count of Reuss-Lobenstein, Heinrich VIII becoming Count of Reuss-Hirschberg and
Heinrich X becoming the Count of Reuss-Ebersdorf.
</item 20>
=== END ITEM id=65daee481563f363 ===
