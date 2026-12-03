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

This file has 8 items.

=== ITEM id=dd93044d8f8ba3a3 ===
Gold sentences and facts:
Sentence 0: Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
  Fact 0.0: Drac's Night Out is the title of an unreleased video game.
  Fact 0.1: Drac's Night Out was developed by Mark Lesser and Rex Bradford of Microsmiths.
  Fact 0.2: Drac's Night Out was produced for the Nintendo Entertainment System.
  Fact 0.3: Drac's Night Out featured the sponsorship of the Reebok Pump shoe.
Sentence 1: During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However, competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most notable holdouts.
  Fact 1.0: During the NES era, Nintendo maintained exclusive control over titles released for the system.
  Fact 1.1: Nintendo had to approve every game released for the NES.
  Fact 1.2: Each third-party NES developer could release only up to five games per year.
  Fact 1.3: Some third parties got around the five-games-per-year limit by using different names, such as Konami's 'Ultra Games' brand.
  Fact 1.4: NES games from third parties could not be released on another console within two years.
  Fact 1.5: Nintendo was the exclusive manufacturer and supplier of NES cartridges.
  Fact 1.6: Competition from Sega's console brought an end to this practice.
  Fact 1.7: In 1991, Acclaim began releasing games for both platforms.
  Fact 1.8: Most of Nintendo's other licensees followed suit over the next several years.
  Fact 1.9: Capcom was one of the most notable holdouts; it licensed some games to Sega instead of producing them directly.
  Fact 1.10: Square was one of the most notable holdouts.
Sentence 2: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 2.0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console.
  Fact 2.1: The Nintendo Entertainment System was developed and manufactured by Nintendo.
  Fact 2.2: The NES was initially released in Japan as the Family Computer (also known as Famicom and abbreviated as FC) on July 15, 1983.
  Fact 2.3: The NES was released in North America during 1985.
  Fact 2.4: The NES was released in Europe during 1986.
  Fact 2.5: The NES was released in Australia in 1987.
  Fact 2.6: In South Korea, the NES was known as the Hyundai Comboy.
  Fact 2.7: In South Korea, the NES was distributed by SK Hynix, which was then known as Hyundai Electronics.
  Fact 2.8: The NES was succeeded by the Super Nintendo Entertainment System.

Retrieved items:
<item 1>
Robodemons
Robodemons is an action video game with shooting elements that was released for the Nintendo Entertainment System by Color Dreams on December 20, 1989. Like all
Color Dreams games, Robodemons was not officially licensed by Nintendo.
</item 1>

<item 2>
Groove Games
Groove Games was a Canadian developer and publisher of video game. Established in 2001, Groove Games had published more than 20 retail game titles on the PC,
Xbox, and PlayStation 2 platforms.
</item 2>

<item 3>
Tetrisphere
Tetrisphere is a falling block puzzle video game for the Nintendo 64 (N64) console. Developed by Canadian company H2O Entertainment, a nearly complete version
of the game was originally slated for release on the Atari Jaguar in early 1995. After Nintendo obtained its publishing rights, "Tetrisphere" was reworked for
the N64 and released on the platform in North America on August 11, 1997, and the PAL regions in February 1998.
</item 3>

<item 4>
Yoshi's Story
Yoshi's Story is a side-scrolling platform game published and developed by Nintendo for the Nintendo 64. It was first released in Japan in December 1997, and
worldwide the following year. It was re-released on the Wii's Virtual Console service in 2007, and later for the Wii U's Virtual Console in 2016.
</item 4>

<item 5>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 5>

<item 6>
Dragon Knight 4
Dragon Knight 4 (ドラゴンナイト４) is an erotic role-playing video game developed by ELF Corporation and released only in Japan for several platforms between 1994 and
1997. In 1994, the game first became available for PC MS-DOS, NEC PC-9801 and X68000, with a censored version ported to the Super Nintendo Entertainment System
in 1996 and later to the PC-FX, PlayStation and Sega Saturn in 1997. It was also adapted into illustrated novels and an anime miniseries.
</item 6>

<item 7>
New Super Mario Bros. Wii
New Super Mario Bros. Wii is a 2009 side - scrolling platform video game developed and published by Nintendo for the Wii. A sequel to New Super Mario Bros., the
game was released worldwide in November 2009, and in Japan the following month. A high - definition remastered port for the Nvidia Shield TV was released
exclusively in China in December 2017.
</item 7>

<item 8>
Philips CD-i
Philips at first marketed CD-i as a family entertainment product, and avoided mentioning video games to not compete against game consoles. Early software
releases focused heavily on educational, music, and self-improvement titles, with only a few games, many of them adaptations of board games such as Connect
Four. However, the system was handily beaten in the market for multimedia devices by cheap low-end PCs, and the games were the best-selling software. By 1993
Philips encouraged MS-DOS and console developers to create games, introduced a $250 peripheral with more memory and support for full-motion video, and added to
new consoles a second controller port for multiplayer games.The attempts to develop a foothold in the games market were unsuccessful, as the system was designed
strictly as a multimedia player and thus was under-powered compared to other gaming platforms on the market in most respects. Earlier CD-i games included
entries in popular Nintendo franchises, although those games were not developed by Nintendo. Specifically, a Mario game (titled Hotel Mario), and three Legend
of Zelda games were released: Zelda: The Wand of Gamelon, Link: The Faces of Evil and Zelda's Adventure.
</item 8>

<item 9>
Kirby's Return to Dream Land
Kirby's Return to Dream Land, released in Europe and Australia as Kirby's Adventure Wii, is a "Kirby" video game and the twelfth platform installment of the
series, developed by HAL Laboratory, and published by Nintendo. While "Kirby's Epic Yarn" was released in 2010, "Kirby's Return to Dream Land" is the first
traditional "Kirby" platforming home console game since "", which was released in 2000 for the Nintendo 64. The title was released in North America on October
24, 2011, in Japan on October 27, 2011, in Europe on November 25, 2011, and in Australia on December 1, 2011.
</item 9>

<item 10>
Kirby's Dream Land
Kirby's Dream Land is an action platform video game developed by HAL Laboratory and published by Nintendo for the Game Boy. Released in 1992, it is the first
video game in the "Kirby" series and the debut of Kirby. As the inaugural "Kirby" title it created many conventions that would appear in later games in the
series. However, Kirby's iconic copy ability would not appear until "Kirby's Adventure", released less than one year later.
</item 10>

<item 11>
Super Mario Bros. 3
Super Mario Bros. 3 is a platform video game developed and published by Nintendo for the Nintendo Entertainment System (NES). It was first released in Japan on
October 23, 1988, and later in North America on February 12, 1990. The game was developed by Nintendo Entertainment Analysis and Development, led by Shigeru
Miyamoto and Takashi Tezuka. Enhanced remakes were later released on the Super NES in 1993 and the Game Boy Advance in 2003. The game has been re-released as a
Virtual Console title for the Wii, Nintendo 3DS, and Wii U consoles.
</item 11>

<item 12>
Donkey Kong
The games of the first genre are mostly single - screen platform / action puzzle types, featuring Donkey Kong as the opponent in an industrial construction
setting. Donkey Kong first made his appearance in the 1981 arcade machine called Donkey Kong, in which he faced Mario, now Nintendo's flagship character. This
game was also the first appearance of Mario, pre-dating the well - known Super Mario Bros. by four years. In 1994, the series was revived as the Donkey Kong
Country series, featuring Donkey Kong and his clan as protagonists in their native jungle setting versus a variety of anthropomorphic enemies, usually against
the Kremlings, a clan of crocodiles, and their leader King K. Rool. These are side - scrolling platform games. Titles outside these two genres have included
rhythm games (Donkey Konga), racing games (Diddy Kong Racing), and edutainment (Donkey Kong Jr. Math).
</item 12>

<item 13>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 13>

<item 14>
Nintendo Entertainment System
Nintendo was not as restrictive as Sega, which did not permit third-party publishing until Mediagenic in late summer 1988. Nintendo's intention, however, was to
reserve a large part of NES game revenue for itself. Nintendo required that they be the sole manufacturer of all cartridges, and that the publisher had to pay
in full before the cartridges for that game be produced. Cartridges could not be returned to Nintendo, so publishers assumed all the risk. As a result, some
publishers lost more money due to distress sales of remaining inventory at the end of the NES era than they ever earned in profits from sales of the games.
Because Nintendo controlled the production of all cartridges, it was able to enforce strict rules on its third-party developers, which were required to sign a
contract by Nintendo that would obligate these parties to develop exclusively for the system, order at least 10,000 cartridges, and only make five games per
year. A 1988 shortage of DRAM and ROM chips also reportedly caused Nintendo to only permit 25% of publishers' requests for cartridges. This was an average
figure, with some publishers receiving much higher amounts and others almost none.
</item 14>

<item 15>
Philips CD-i
Nintendo and Philips had established an agreement to co-develop a CD-ROM enhancement for the Super Nintendo Entertainment System due to licensing disagreements
with Nintendo's previous partner Sony (an agreement that produced a prototype console called the SNES-CD). While Philips and Nintendo never released such a
CD-ROM add-on, Philips was still contractually allowed to continue using Nintendo characters.
</item 15>

<item 16>
Drac's Night Out
Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo
Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
</item 16>

<item 17>
Warlocked
Warlocked is a real-time strategy video game developed by Bits Studios and published by Nintendo for the Game Boy Color. Critical reception towards the game was
positive, it received a score of 86% on review aggregation website GameRankings. IGN named the game as the Best Game Boy Strategy game of 2000, and would later
list the game as one they would like to see on a hypothetical Virtual Console platform for the Nintendo DSi, owing partially due to its real-time strategy
interface. A sequel to the game, titled "Wizards", was in development for the Game Boy Advance, but was cancelled due to the lack of a publisher.
</item 17>

<item 18>
Super Smash Bros.
The gameplay objective differs from that of traditional fighters by aiming to knock opponents off of the stage instead of depleting life bars. The original
Super Smash Bros., released in 1999 for the Nintendo 64, had a small budget and was originally a Japan - only release, but its domestic success led to a
worldwide release. The series achieved even greater success with the release of Super Smash Bros. Melee, which was released in 2001 for the GameCube and became
the best - selling game on that system. A third installment, Super Smash Bros. Brawl, was released in 2008 for the Wii. Although HAL Laboratory has been the
developer of the first two titles, the third game was developed through the collaboration of several companies. The fourth and fifth installments, Super Smash
Bros. for Nintendo 3DS and Wii U, were released in 2014 for the Nintendo 3DS and Wii U, respectively. The 3DS installment was the first series title to be
released on a handheld platform.
</item 18>

<item 19>
Nintendo Entertainment System
Nintendo's near monopoly on the home video game market left it with a degree of influence over the industry. Unlike Atari, which never actively courted
third-party developers (and even went to court in an attempt to force Activision to cease production of Atari 2600 games), Nintendo had anticipated and
encouraged the involvement of third-party software developers; strictly, however, on Nintendo's terms. Some of the Nintendo platform-control measures were
adopted by later console manufacturers such as Sega, Sony, and Microsoft, although not as stringent.
</item 19>

<item 20>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 20>
=== END ITEM id=dd93044d8f8ba3a3 ===

=== ITEM id=35be653fd7e59925 ===
Gold sentences and facts:
Sentence 0: When the Winter War broke out the Finnish Navy moved to occupy the de-militarized Åland Islands and to protect merchant shipping. In the first month of the war, battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto. At Koivisto and Hanko, the batteries forced Soviet battleships to retire with damage. Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed. In December 1939 the ice became so thick that only the ice-breakers could still move. The two coastal defence ships were moved to the harbour in Turku where they were used to strengthen the air-defences of the city. They remained there for the rest of the war.
  Fact 0.0: When the Winter War broke out, the Finnish Navy moved to occupy the de-militarized Åland Islands.
  Fact 0.1: When the Winter War broke out, the Finnish Navy moved to protect merchant shipping.
  Fact 0.2: In the first month of the war, battles were fought between Soviet ships and Finnish coastal batteries at Hanko, Finland, Utö and Koivisto.
  Fact 0.3: At Koivisto and at Hanko, the Finnish batteries forced Soviet battleships to retire with damage.
  Fact 0.4: Finnish efforts to use the submarines Vesikko and Saukko to sink Soviet capital ships failed.
  Fact 0.5: In December 1939 the ice became so thick that only the ice-breakers could still move.
  Fact 0.6: The two coastal defence ships were moved to the harbour in Turku.
  Fact 0.7: The two coastal defence ships were used to strengthen the air-defences of the city of Turku.
  Fact 0.8: The two coastal defence ships remained in Turku for the rest of the war.
Sentence 1: Ilmarinen was a Finnish Navy "Panssarilaiva" ("Armored ship"; a coastal defence ship by British classification). The unit was constructed at the Crichton-Vulcan shipyard in Turku, Finland, and named after the mythological hero Ilmarinen from the Finnish national epic, the Kalevala. "Ilmarinen" was the flagship of the Navy from 1 May 1933 until her demise on 13 September 1941.
  Fact 1.0: Ilmarinen was a Finnish Navy ship of the type Panssarilaiva, meaning Armored ship.
  Fact 1.1: Ilmarinen was a coastal defence ship by British classification.
  Fact 1.2: The ship Ilmarinen was constructed at the Crichton-Vulcan shipyard in Turku, Finland.
  Fact 1.3: The ship Ilmarinen was named after the mythological hero Ilmarinen from the Finnish national epic, the Kalevala.
  Fact 1.4: Ilmarinen was the flagship of the Navy from 1 May 1933.
  Fact 1.5: Ilmarinen was the flagship of the Navy until her demise on 13 September 1941.

Retrieved items:
<item 1>
Suomi KP/-31
The Suomi KP/-31 went into serial production in 1931 by Tikkakoski Oy and most of these weapons were bought by the Finnish Defence Forces. The Finnish Defence
Forces were equipped with about 4000 Suomi KP/-31 submachine guns when the Winter War started. During the course of the war, the design was altered in February
of 1942 with the addition of a muzzle brake, which increased the submachine gun's overall length by 55 mm and weight by half a pound. The revised version was
designated KP/-31 "SJR" ("suujarru", or "muzzle brake"). Aimo Lahti was displeased with this revision, believing that it decreased muzzle velocity and reduced
the weapon's reliability, and even sought in vain to have the unknown muzzle brake's designer court-martialed. Ultimately, roughly half of the KP/-31s in
Finnish service were of the SJR version.
</item 1>

<item 2>
Juhani Kaskeala
Admiral Pauli Juhani Kaskeala (born 26 July 1946, Kuopio) is a senior Finnish admiral and was Chief of Defence of the Finnish Defence Forces from 2001 to August
1, 2009.
</item 2>

<item 3>
Finnish coastal defence ship Väinämöinen
Väinämöinen was a Finnish coastal defence ship, the sister ship of the Finnish Navy's flagship and also the first ship of her class. She was built at the
Crichton-Vulcan shipyard in Turku and was launched in 1932. Following the end of the Continuation War, "Väinämöinen" was handed over to the Soviet Union as war
reparations and renamed Vyborg. The ship remained in Soviet hands until her scrapping in 1966.
</item 3>

<item 4>
Battle of the Dalmatian Channels
The Battle of the Dalmatian Channels was a three-day confrontation between three tactical groups of Yugoslav Navy ships and coastal artillery, and a detachment
of naval commandos of the Croatian Navy fought on 14–16 November 1991 during the Croatian War of Independence. On 14 November, the commandos torpedoed the
"Mirna"-class patrol boat PČ-176 "Mukos" close to the island of Brač in the Split Channel of the Adriatic Sea, prompting a Yugoslav naval bombardment of Brač
and Šolta Island the same day. The drifting "Mukos" was salvaged by Croatian civilian boats and was beached at Nečujam bay.
</item 4>

<item 5>
Finnish coastal defence ship Ilmarinen
Ilmarinen was a Finnish Navy "Panssarilaiva" ("Armored ship"; a coastal defence ship by British classification). The unit was constructed at the Crichton-Vulcan
shipyard in Turku, Finland, and named after the mythological hero Ilmarinen from the Finnish national epic, the Kalevala. "Ilmarinen" was the flagship of the
Navy from 1 May 1933 until her demise on 13 September 1941.
</item 5>

<item 6>
Taisto-class motor torpedo boat
In 1943, the Finnish Navy was in great need for new motor torpedo boats and the Finnish ship designer Jarl Linblom studied the Finnish Navy's Italian-designed
motor torpedo boats and improved the design. The improved hull design gave them better seaworthiness and the boats could reach up to without armament. Six were
manufactured at "Turun Veneveistämö" during the war, and called the "Taisto class".
</item 6>

<item 7>
Finnish Navy
When the Winter War broke out the Finnish Navy moved to occupy the de-militarized Åland Islands and to protect merchant shipping. In the first month of the war,
battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto. At Koivisto and Hanko, the batteries forced Soviet
battleships to retire with damage. Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed. In December 1939 the ice
became so thick that only the ice-breakers could still move. The two coastal defence ships were moved to the harbour in Turku where they were used to strengthen
the air-defences of the city. They remained there for the rest of the war.
</item 7>

<item 8>
HMS Leeds Castle (P258)
HMS "Leeds Castle" (P258) was a Castle-class patrol ship built by Hall, Russell & Company of Aberdeen, Scotland for the Royal Navy. She was launched in October
1980 and commissioned the following August. She was involved in the 1982 Falklands War, operating between the British territories of Ascension Island, South
Georgia, and the Falkland Islands as a dispatch vessel commanded by Lieutenant-Commander Colin Hamilton.
</item 8>

<item 9>
Military history of Italy during World War II
On 10 June 1940, as the French government fled to Bordeaux during the German invasion, declaring Paris an open city, Mussolini felt the conflict would soon end
and declared war on Britain and France. As he said to the Army's Chief - of - Staff, Marshal Badoglio:
</item 9>

<item 10>
R-class patrol boat
The R-class patrol boats was a class of Finnish patrol boats, originally constructed as coastal minesweepers. They were modified into patrol boats by the end of
the 1960s and transferred to the Patrol Flotilla and later to the 7th Missile Flotilla. They were then used for sea patrol and as anti-submarine warfare
vessels. They were stricken from the Finnish Navy list in the 1990s. The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger and the
vessels are therefore sometimes referred to as the Rihtniemi and "Ruissalo" classes. However, the Finnish Navy used the designation R class for all five
vessels.
</item 10>
=== END ITEM id=35be653fd7e59925 ===

=== ITEM id=7514a8c6c798c448 ===
Gold sentences and facts:
Sentence 0: Fort Deposit is a town in Lowndes County, Alabama, United States. Since 1890, it has been the largest town in Lowndes County. At the 2010 census the population was 1,344, up from 1,270 in 2000. It is part of the Montgomery Metropolitan Statistical Area.
  Fact 0.0: Fort Deposit is a town in Lowndes County, Alabama, United States.
  Fact 0.1: Fort Deposit has been the largest town in Lowndes County since 1890.
  Fact 0.2: The population of Fort Deposit was 1,344 at the 2010 census.
  Fact 0.3: The population of Fort Deposit was 1,270 in 2000.
  Fact 0.4: Fort Deposit is part of the Montgomery Metropolitan Statistical Area.
Sentence 1: Hayneville is a town in Lowndes County, Alabama, United States. At the 2010 census the population was 932, down from its record high of 1,177 in 2000. The city is the county seat of Lowndes County. It is also part of the Montgomery Metropolitan Statistical Area. It initially incorporated in 1831, but lapsed, finally reincorporating in 1967. Before 1970, the town appeared only twice on the U.S. Census: in 1850 and 1890. The 1850 estimate of 800 residents ranked it as the largest town in the county at the time.
  Fact 1.0: Hayneville is a town in Lowndes County, Alabama, United States.
  Fact 1.1: The population of Hayneville was 932 at the 2010 census.
  Fact 1.2: The population of Hayneville was down from its record high of 1,177 in 2000.
  Fact 1.3: Hayneville is the county seat of Lowndes County.
  Fact 1.4: Hayneville is part of the Montgomery Metropolitan Statistical Area.
  Fact 1.5: Hayneville initially incorporated in 1831.
  Fact 1.6: Hayneville's incorporation lapsed.
  Fact 1.7: Hayneville reincorporated in 1967.
  Fact 1.8: Before 1970, Hayneville appeared only twice on the U.S. Census: in 1850 and 1890.
  Fact 1.9: The 1850 estimate of 800 residents ranked Hayneville as the largest town in Lowndes County at the time.

Retrieved items:
<item 1>
Decatur Mall
Decatur Mall (formerly Beltline Mall, River Oaks Center, and Colonial Mall Decatur) is a regional shopping mall located southwest of downtown Decatur, Alabama
on State Route 67. The mall is owned and managed by Hull Property Group. It is the only mall in the Decatur Metropolitan Area. Anchor stores include Belk and
Electronic Express. The mall also features a Chuck E. Cheese's.
</item 1>

<item 2>
Hayneville, Alabama
Hayneville is a town in Lowndes County, Alabama, United States. At the 2010 census the population was 932, down from its record high of 1,177 in 2000. The city
is the county seat of Lowndes County. It is also part of the Montgomery Metropolitan Statistical Area. It initially incorporated in 1831, but lapsed, finally
reincorporating in 1967. Before 1970, the town appeared only twice on the U.S. Census: in 1850 and 1890. The 1850 estimate of 800 residents ranked it as the
largest town in the county at the time.
</item 2>

<item 3>
Fort Mitchell, Kentucky
Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States. The population was 8,207 at the 2010 census.
</item 3>

<item 4>
Pleasant Hill, Nevada County, Arkansas
Pleasant Hill is an unincorporated community in Nevada County, Arkansas, United States. Pleasant Hill is located on Arkansas Highway 19, north-northwest of
Prescott.
</item 4>

<item 5>
Clay Hill, Alabama
Clay Hill, also spelled Clayhill, is an unincorporated community in Marengo County, Alabama, United States. Clay Hill was established prior to the American
Civil War. It had a post office at one time, but it no longer exists.
</item 5>

<item 6>
Pleasant Hill, Saline County, Arkansas
Pleasant Hill is an unincorporated community in Saline County, Arkansas, United States. Pleasant Hill is north of Benton. The Pleasant Hill Methodist Church,
which is listed on the National Register of Historic Places, is located in Pleasant Hill. Pleasant Hill was established before the Civil War as an agricultural
community. The church has historically served as a community center and hosts a community reunion on the third Sunday of July each year.
</item 6>

<item 7>
Fort Kent (CDP), Maine
Fort Kent is a census-designated place (CDP) that comprises the main village in the town of Fort Kent in Aroostook County, Maine. In 2010 Fort Kent's population
was 2,488 of 4,097 for the entire town.
</item 7>

<item 8>
Fort Washita
Fort Washita is the former United States military post and National Historic Landmark located in Durant, Oklahoma on SH 199. Established in 1842 by General
(later President) Zachary Taylor to protect citizens of the Choctaw and Chickasaw Nations from the Plains Indians it was later abandoned by Federal forces at
the beginning of the American Civil War. Confederate troops held the post until the end of the war when they burned the remaining structures. It was never
reoccupied by the United States military. After years in private hands the Oklahoma Historical Society bought the fort grounds in 1962 and restored the site.
Today the Fort Washita Historic Site and Museum is a tourist attraction and hosts several events throughout the year.
</item 8>

<item 9>
Fort Deposit, Alabama
Fort Deposit is a town in Lowndes County, Alabama, United States. Since 1890, it has been the largest town in Lowndes County. At the 2010 census the population
was 1,344, up from 1,270 in 2000. It is part of the Montgomery Metropolitan Statistical Area.
</item 9>

<item 10>
Tallahassee, Florida
Tallahassee / ˌtæləˈhæsi / is the capital of the U.S. state of Florida. It is the county seat and only incorporated municipality in Leon County. Tallahassee
became the capital of Florida, then the Florida Territory, in 1824. In 2016, the population was 190,894, making it the 7th - largest city in the U.S state of
Florida, and the 126th - largest city in the United States. The population of the Tallahassee metropolitan area was 379,627 as of 2016. Tallahassee is the
largest city in the Florida Panhandle region, and the main center for trade and agriculture in the Florida Big Bend and Southwest Georgia regions.
</item 10>
=== END ITEM id=7514a8c6c798c448 ===

=== ITEM id=7f52b89c6309934e ===
Gold sentences and facts:
Sentence 0: "Addicted" is Ace Young's second single, after his 2006 song "Scattered". "Addicted" is the first and only single from his self-titled 2008 CD. The song was written by Desmond Child and Andreas Carlsson, who was part of the team who wrote for the Backstreet Boys. It was produced by Desmond Child.
  Fact 0.0: 'Addicted' is Ace Young's second single.
  Fact 0.1: 'Addicted' came after Ace Young's 2006 song 'Scattered'.
  Fact 0.2: 'Addicted' is the first and only single from Ace Young's self-titled 2008 CD.
  Fact 0.3: 'Addicted' was written by Desmond Child and Andreas Carlsson.
  Fact 0.4: Andreas Carlsson was part of the team who wrote for the Backstreet Boys.
  Fact 0.5: 'Addicted' was produced by Desmond Child.
Sentence 1: Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up Diana DeGarmo on stage – which she accepted.
  Fact 1.0: Phillips became the winner.
  Fact 1.1: Phillips beat Sanchez.
  Fact 1.2: Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up Diana DeGarmo on stage.
  Fact 1.3: Diana DeGarmo accepted Ace Young's proposal.

Retrieved items:
<item 1>
American Idol
American Idol has traditionally released studio recordings of contestants' performances as well as the winner's coronation single for sale. For the first five
seasons, the recordings were released as a compilation album at the end of the season. All five of these albums reached the top ten in Billboard 200 which made
then American Idol the most successful soundtrack franchise of any motion picture or television program. Starting late in season five, individual performances
were released during the season as digital downloads, initially from the American Idol official website only. In season seven the live performances and studio
recordings were made available during the season from iTunes when it joined as a sponsor. In Season ten the weekly studio recordings were also released as
compilation digital album straight after performance night.
</item 1>

<item 2>
American Idol
A special tribute to Simon Cowell was presented in the finale for his final season with the show. Many figures from the show's past, including Paula Abdul, made
an appearance.
</item 2>

<item 3>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 3>

<item 4>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 4>

<item 5>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 5>

<item 6>
American Idol
David Archuleta's performance of John Lennon's "Imagine" was considered by many as one of the best of the season. Jennifer Lopez, who was brought in as a judge
in season ten, called it a beautiful song-moment that she will never forget. Jason Castro's semi-final performance of "Hallelujah" also received considerable
attention, and it propelled Jeff Buckley's version of the song to the top of the Billboard digital song chart. This was the first season in which contestants'
recordings were released onto iTunes after their performances, and although sales information was not released so as not to prejudice the contest, leaked
information indicated that contestants' songs frequently reached the top of iTunes sales charts.
</item 6>

<item 7>
Addicted (Ace Young song)
"Addicted" is Ace Young's second single, after his 2006 song "Scattered". "Addicted" is the first and only single from his self-titled 2008 CD. The song was
written by Desmond Child and Andreas Carlsson, who was part of the team who wrote for the Backstreet Boys. It was produced by Desmond Child.
</item 7>

<item 8>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 8>

<item 9>
American Idol
Idol Gives Back is a special charity event started in season six featuring performances by celebrities and various fund-raising initiatives. This event was also
held in seasons seven and nine and has raised nearly $185 million in total.
</item 9>

<item 10>
America's Got Talent
During the live shows, a group of acts ranging from only a Top 20 (season two), to as many as 60, compete for viewers' and judges' votes. In the first season,
the judges could not end an act's performance, but could either ``check ''or`` X'' the performance during their critique. Since season two (2007), judges have
been able to end an act's performance early, and the ``check ''was removed. Generally, acts each perform first in a live round consisting of a series of
quarterfinals. In seasons with YouTube auditions, the round of live judging of YouTube finalists takes place then, as part of these quarterfinals. Then there
may be additional shows for`` Wild Card'' acts -- acts that one or more of the judges select to be given one more chance for audience vote despite previous
elimination. From these shows, the existing group is narrowed through votes by the public and / or the judges (depending on the season).
</item 10>
=== END ITEM id=7f52b89c6309934e ===

=== ITEM id=78d77e6f4a516a60 ===
Gold sentences and facts:
Sentence 0: Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
  Fact 0.0: Tracks include Tucson Raceway Park and Rillito Downs.
  Fact 0.1: Tucson Raceway Park hosts NASCAR-sanctioned auto racing events.
  Fact 0.2: Tucson Raceway Park is one of only two asphalt short tracks in Arizona.
  Fact 0.3: Rillito Downs is an in-town destination on weekends in January and February each year.
  Fact 0.4: Rillito Downs is a historic track.
  Fact 0.5: Rillito Downs held the first organized quarter horse races in the world.
  Fact 0.6: Rillito Downs still holds quarter horse races.
  Fact 0.7: The Rillito Downs racetrack is threatened by development.
  Fact 0.8: The Moltacqua racetrack was another historic horse racetrack.
  Fact 0.9: The Moltacqua racetrack was located on what is now Sabino Canyon Road and Vactor Ranch Trail.
  Fact 0.10: The Moltacqua racetrack no longer exists.
Sentence 1: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 1.0: Pima County Natural Resources, Parks and Recreation is an agency within Pima County, Arizona.
  Fact 1.1: Pima County Natural Resources, Parks and Recreation manages the natural resources of Pima County.
  Fact 1.2: Pima County Natural Resources, Parks and Recreation manages the parks of Pima County.
  Fact 1.3: Pima County Natural Resources, Parks and Recreation manages the recreation offerings of Pima County.
  Fact 1.4: Pima County includes Tucson, AZ.
Sentence 2: Helvetia is a populated place in Pima County, Arizona, that was settled in 1891 and abandoned in the early 1920s. Helvetia is an ancient name for Switzerland.
  Fact 2.0: Helvetia is a populated place in Pima County, Arizona.
  Fact 2.1: Helvetia was settled in 1891.
  Fact 2.2: Helvetia was abandoned in the early 1920s.
  Fact 2.3: Helvetia is an ancient name for Switzerland.

Retrieved items:
<item 1>
Lake Helena
Lake Helena is a body of water along Prickly Pear Creek in the Helena Valley of Lewis and Clark County in southwestern Montana. It is in size and is above sea
level.
</item 1>

<item 2>
Devil's Courthouse
Devil's Courthouse is a mountain in the Appalachian Mountains of western North Carolina in the United States of America. The mountain is located at the Western
edge of the Pisgah National Forest about 10 miles (16 kilometers) northwest of Brevard and 28 miles (45 kilometers) southwest of Asheville. Located at milepost
422.4 (kilometer 679.8 km) of the Blue Ridge Parkway, the Devil's Courthouse has a moderate/strenuous trail climbing a half mile to its peak where panoramic
views can be seen.
</item 2>

<item 3>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 3>

<item 4>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 4>

<item 5>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 5>

<item 6>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 6>

<item 7>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 7>

<item 8>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 8>

<item 9>
Helvetia, Arizona
Helvetia is a populated place in Pima County, Arizona, that was settled in 1891 and abandoned in the early 1920s. Helvetia is an ancient name for Switzerland.
</item 9>

<item 10>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 10>
=== END ITEM id=78d77e6f4a516a60 ===

=== ITEM id=06720de2dc1aadb0 ===
Gold sentences and facts:
Sentence 0: Today the boundaries of the Ukrainian language to the Russian language are still not drawn clearly, with an intermediate dialect between them, called Surzhyk, developing in Ukraine.
  Fact 0.0: The boundaries of the Ukrainian language to the Russian language are still not drawn clearly today.
  Fact 0.1: An intermediate dialect between Ukrainian and Russian, called Surzhyk, is developing in Ukraine.
Sentence 1: In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the Soviet president.
  Fact 1.0: In mid-November, The Shevchenko Ukrainian Language Society was officially registered.
  Fact 1.1: On November 19, 1989, a public gathering in Kiev attracted thousands of mourners, friends and family.
  Fact 1.2: The November 19, 1989 gathering was for the reburial in Ukraine of three inmates of Gulag Camp No. 36 in Perm in the Ural Mountains.
  Fact 1.3: The three reburied inmates were human-rights activists Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn.
  Fact 1.4: Gulag Camp No. 36 in Perm was infamous.
  Fact 1.5: The remains of the three reburied inmates were reinterred in Baikove Cemetery.
  Fact 1.6: On November 26, 1989, a day of prayer and fasting was proclaimed by Cardinal Myroslav Lubachivsky.
  Fact 1.7: Thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II and Soviet President Gorbachev.
  Fact 1.8: On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic congregations to register as legal organizations.
  Fact 1.9: The decree was proclaimed on December 1.
  Fact 1.10: The proclamation of the decree coincided with a meeting at the Vatican between the pope and the Soviet president.
Sentence 2: In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras Shevchenko.
  Fact 2.0: In late February, large public rallies took place in Kiev to protest the election laws.
  Fact 2.1: The late February rallies took place on the eve of the March 26 elections to the USSR Congress of People's Deputies.
  Fact 2.2: The late February rallies called for the resignation of Volodymyr Scherbytsky, first secretary of the Communist Party of Ukraine.
  Fact 2.3: Volodymyr Scherbytsky was lampooned as 'the mastodon of stagnation.'
  Fact 2.4: The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev.
  Fact 2.5: On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv.
  Fact 2.6: The February 26, 1989 Lviv service marked the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras Shevchenko.

Retrieved items:
<item 1>
Leonid Brezhnev
In domestic affairs, he presided over a steady decline in morale, marked by corruption, inefficiency, and rapidly widening weakness in technological advances,
especially computers. Nevertheless he was a force for political stability inside the Kremlin, maintaining his power despite his rapidly declining health after
1975.
</item 1>

<item 2>
Dissolution of the Soviet Union
On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian
tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber
of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law,
and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since
December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the
Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by
Russia ceased operation, and individual republics assumed the central government's role.
</item 2>

<item 3>
Oleg Petrovich Orlov
Oleg Petrovich Orlov (born April 4, 1953 in Moscow) is a biologist, participator in post-soviet human rights movements in Russia, chairman of the Board of Human
Rights Center “Memorial,” executive board member of the Center's International, Historic-Educational Society. From 2004-2006 was in the President of the Russian
Federation's council for the development of civil society and human rights institutions. Laureate of the “For Freedom of Thought” award, given in honor of
Andrei Sakharov (2009). Member of the federal political council movement “Solidarity.”
</item 3>

<item 4>
Vitaliy Kononov
Vitaly Mykolayovych Kononov (; born 2 April 1950 in Kobuleti, Adjara) was a candidate in the 2004 Ukrainian presidential election, nominated by the Green Party
of Ukraine, which he then chaired. He was a national deputy of Ukraine, and been concerned with issues such as youth politics, physical training and sport.
Since 1999, he has been a member of the Board of Ukrainian-wide union of democratic forces "Consent". He was also a presidential candidate in 1999, receiving
0.29% of the votes and finished 11th of 13 candidates.
</item 4>

<item 5>
Slavko Šurdonja
Slavko Šurdonja (1 October 1912 in Sušak – 8 January 1943 in Belgrade) was a Croatian, Yugoslav international, football player.
</item 5>

<item 6>
Dissolution of the Soviet Union
In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's
Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of
stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people
participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras
Shevchenko.
</item 6>

<item 7>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 7>

<item 8>
Dissolution of the Soviet Union
On September 30, 1989, thousands of Belorussians, denouncing local leaders, marched through Minsk to demand additional cleanup of the 1986 Chernobyl disaster
site in Ukraine. Up to 15,000 protesters wearing armbands bearing radioactivity symbols and carrying the banned red-and-white Belorussian national flag filed
through torrential rain in defiance of a ban by local authorities. Later, they gathered in the city center near the government's headquarters, where speakers
demanded resignation of Yefrem Sokolov, the republic's Communist Party leader, and called for the evacuation of half a million people from the contaminated
zones.
</item 8>

<item 9>
Yosyf Zisels
He was a member of the Ukrainian Helsinki group (UHG), involved in the samizdat movement, human rights activist, prominent activist in the Jewish movement in
Ukraine, and a political prisoner.
</item 9>

<item 10>
Dialect
Today the boundaries of the Ukrainian language to the Russian language are still not drawn clearly, with an intermediate dialect between them, called Surzhyk,
developing in Ukraine.
</item 10>
=== END ITEM id=06720de2dc1aadb0 ===

=== ITEM id=441e7184b4b3a380 ===
Gold sentences and facts:
Sentence 0: During their expedition, Guevara and Granado encounter the poverty of the indigenous peasants, and the movie assumes a greater seriousness once the men gain a better sense of the disparity between the ``haves ''(to which they belong) and the obviously exploited`` have - nots'' (who make up the majority of those they encounter) by traveling on foot. In Chile, for instance, they encounter a penniless and persecuted couple forced onto the road because of their communist beliefs. In a fire - lit scene, Guevara and Granado ashamedly admit to the couple that they are not out looking for work as well. The duo then accompanies the couple to the Chuquicamata copper mine, where Guevara becomes angry at the treatment of the workers.
  Fact 0.0: During their expedition, Guevara and Granado encounter the poverty of indigenous peasants.
  Fact 0.1: The movie assumes a greater seriousness once Guevara and Granado gain a better sense of the disparity between the haves and the have-nots.
  Fact 0.2: Guevara and Granado belong to the haves.
  Fact 0.3: The have-nots are exploited and make up the majority of the people Guevara and Granado encounter.
  Fact 0.4: Guevara and Granado gain this sense of disparity by traveling on foot.
  Fact 0.5: In Chile, Guevara and Granado encounter a penniless and persecuted couple.
  Fact 0.6: The couple is forced onto the road because of their communist beliefs.
  Fact 0.7: In a fire-lit scene, Guevara and Granado ashamedly admit to the couple that they are not out looking for work as well.
  Fact 0.8: Guevara and Granado then accompany the couple to the Chuquicamata copper mine.
  Fact 0.9: Guevara becomes angry at the treatment of the workers at the Chuquicamata copper mine.
Sentence 1: San Clemente is a city and commune administered by the municipality of San Clemente, located in the Talca Province of Chile's Maule Region.
  Fact 1.0: San Clemente is a city and commune.
  Fact 1.1: San Clemente is administered by the municipality of San Clemente.
  Fact 1.2: San Clemente is located in the Talca Province of Chile's Maule Region.

Retrieved items:
<item 1>
Naval Auxiliary Landing Field San Clemente Island
Naval Auxiliary Landing Field (NALF) San Clemente Island , also known as Frederick Sherman Field, is a military airport located on San Clemente Island, in Los
Angeles County, California, USA. It has been owned by the United States Navy since 1937, but came into its current importance during the past decade. It is the
Navy's only remaining live fire range. San Clemente is the southernmost Channel Island, covering 57 square miles (150 km²). The island is approximately 21 nmi
(39 km) long and is 4.5 nmi (8 km) across at its widest point. It lies 55 nmi (102 km) south of Long Beach and 68 nmi (130 km) west of San Diego, California.
</item 1>

<item 2>
Valdes Peninsula
The coastline is inhabited by marine mammals, like sea lions, elephant seals and fur seals. Southern right whales can be found in Golfo Nuevo and Golfo San
José, protected bodies of water located between the peninsula and the Patagonian mainland. These baleen whales come here between May and December, for mating
and giving birth, because the water in the gulf is quieter and warmer than in the open sea. Orcas can be found off the coast, in the open sea off the peninsula.
In this area, they are known to beach themselves on shore to capture sea lions and elephant seals.
</item 2>

<item 3>
Cuevas de San Clemente
Cuevas de San Clemente is a municipality located in the province of Burgos, Castile and León, Spain. According to the 2004 census (INE), the municipality has a
population of 59 inhabitants.
</item 3>

<item 4>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 4>

<item 5>
San Clemente, Chile
San Clemente is a city and commune administered by the municipality of San Clemente, located in the Talca Province of Chile's Maule Region.
</item 5>

<item 6>
The Motorcycle Diaries (film)
During their expedition, Guevara and Granado encounter the poverty of the indigenous peasants, and the movie assumes a greater seriousness once the men gain a
better sense of the disparity between the ``haves ''(to which they belong) and the obviously exploited`` have - nots'' (who make up the majority of those they
encounter) by traveling on foot. In Chile, for instance, they encounter a penniless and persecuted couple forced onto the road because of their communist
beliefs. In a fire - lit scene, Guevara and Granado ashamedly admit to the couple that they are not out looking for work as well. The duo then accompanies the
couple to the Chuquicamata copper mine, where Guevara becomes angry at the treatment of the workers.
</item 6>

<item 7>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 7>

<item 8>
Mission San Juan Capistrano (Texas)
Mission San Juan Capistrano (originally christened in 1716 as "La Misión San José de los Nazonis" and located in East Texas) was founded in 1731 by Spanish
Catholics of the Franciscan Order, on the eastern banks of the San Antonio River in present-day San Antonio, Texas. The new settlement (part of a chain of
Spanish missions) was named for a 15th-century theologian and warrior priest who resided in the Abruzzo region of Italy. The mission San Juan was named after
Saint John of Capestrano.
</item 8>

<item 9>
Clements, California
Clements is an unincorporated community in San Joaquin County, California, United States. Clements is located on California State Route 12 and California State
Route 88 east-northeast of Lodi. Although it is unincorporated, Clements has a post office with ZIP code 95227.
</item 9>

<item 10>
Roman Catholic Diocese of San Luis
The Roman Catholic Diocese of San Luis, is located in the city of San Luis, capital city of San Luis Province in the Cuyo region of Argentina.
</item 10>
=== END ITEM id=441e7184b4b3a380 ===

=== ITEM id=e30404dba9bbfcd6 ===
Gold sentences and facts:
Sentence 0: The Code of Conduct and the Vietnam War is a report from an individual research project conducted by John McCain, Commander, United States Navy, at the National War College. It has a 44 pages and was released on April 8, 1974.
  Fact 0.0: The Code of Conduct and the Vietnam War is a report from an individual research project.
  Fact 0.1: The research project was conducted by John McCain, Commander, United States Navy, at the National War College.
  Fact 0.2: The report has 44 pages.
  Fact 0.3: The report was released on April 8, 1974.
Sentence 1: Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993. The committee's report, which Kerry endorsed, stated there was "no compelling evidence that proves that any American remains alive in captivity in Southeast Asia." In 1994 the Senate passed a resolution, sponsored by Kerry and fellow Vietnam veteran John McCain, that called for an end to the existing trade embargo against Vietnam; it was intended to pave the way for normalization. In 1995, President Bill Clinton normalized diplomatic relations with the country of Vietnam.
  Fact 1.0: Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993.
  Fact 1.1: The committee's report, which Kerry endorsed, stated there was "no compelling evidence that proves that any American remains alive in captivity in Southeast Asia."
  Fact 1.2: In 1994 the Senate passed a resolution sponsored by Kerry and fellow Vietnam veteran John McCain.
  Fact 1.3: The 1994 resolution called for an end to the existing trade embargo against Vietnam.
  Fact 1.4: The 1994 resolution was intended to pave the way for normalization.
  Fact 1.5: In 1995, President Bill Clinton normalized diplomatic relations with the country of Vietnam.

Retrieved items:
<item 1>
2004 United States presidential election
In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island
primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only
slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed
suit a couple weeks later. Kuninch did not leave the race officially until July.
</item 1>

<item 2>
John Kerry
In the State Department, Kerry quickly earned a reputation "for being aloof, keeping to himself, and not bothering to read staff memos." Career State Department
officials have complained that power has become too centralized under Kerry's leadership, which slows department operations when Kerry is on one of his frequent
overseas trips. Others in State describe Kerry as having "a kind of diplomatic attention deficit disorder" as he shifts from topic to topic instead of focusing
on long-term strategy. When asked whether he was traveling too much, he responded, "Hell no. I'm not slowing down." Despite Kerry's early achievements, morale
at State is lower than under Hillary Clinton according to department employees. However, after Kerry's first six months in the State Department, a Gallup poll
found he had high approval ratings among Americans as Secretary of State. After a year, another poll showed Kerry's favorability continued to rise. Less than
two years into Kerry's term, the Foreign Policy Magazine's 2014 Ivory Tower survey of international relations scholars asked, "Who was the most effective U.S.
Secretary of State in the past 50 years?"; John Kerry and Lawrence Eagleburger tied for 11th place out of the 15 confirmed Secretaries of State in that period.
</item 2>

<item 3>
John Kerry
In the 2004 Democratic presidential primaries, John Kerry defeated several Democratic rivals, including Sen. John Edwards (D-North Carolina.), former Vermont
Governor Howard Dean and retired Army General Wesley Clark. His victory in the Iowa caucuses is widely believed to be the tipping point where Kerry revived his
sagging campaign in New Hampshire and the February 3, 2004, primary states like Arizona, South Carolina and New Mexico. Kerry then went on to win landslide
victories in Nevada and Wisconsin. Kerry thus won the Democratic nomination to run for President of the United States against incumbent George W. Bush. On July
6, 2004, he announced his selection of John Edwards as his running mate. Democratic strategist Bob Shrum, who was Kerry's 2004 campaign adviser, wrote an
article in Time magazine claiming that after the election, Kerry had said that he wished he'd never picked Edwards, and that the two have since stopped speaking
to each other. In a subsequent appearance on ABC's This Week, Kerry refused to respond to Shrum's allegation, calling it a "ridiculous waste of time."
</item 3>

<item 4>
John Kerry
During his tour on the guided missile frigate USS Gridley, Kerry requested duty in South Vietnam, listing as his first preference a position as the commander of
a Fast Patrol Craft (PCF), also known as a "Swift boat." These 50-foot (15 m) boats have aluminum hulls and have little or no armor, but are heavily armed and
rely on speed. "I didn't really want to get involved in the war", Kerry said in a book of Vietnam reminiscences published in 1986. "When I signed up for the
swift boats, they had very little to do with the war. They were engaged in coastal patrolling and that's what I thought I was going to be doing." However, his
second choice of billet was on a river patrol boat, or "PBR", which at the time was serving a more dangerous duty on the rivers of Vietnam.
</item 4>

<item 5>
2004 United States presidential election
On July 6, John Kerry selected John Edwards as his running mate, shortly before the 2004 Democratic National Convention in Boston, held later that month. Days
before Kerry announced Edwards as his running mate, Kerry gave a short list of three candidates: Sen John Edwards, Rep Dick Gephardt, and Gov Tom Vilsack.
Heading into the convention, the Kerry/Edwards ticket unveiled their new slogan—a promise to make America "stronger at home and more respected in the world."
Kerry made his Vietnam War experience the prominent theme of the convention. In accepting the nomination, he began his speech with, "I'm John Kerry and I'm
reporting for duty." He later delivered what may have been the speech's most memorable line when he said, "the future doesn't belong to fear, it belongs to
freedom", a quote that later appeared in a Kerry/Edwards television advertisement.
</item 5>

<item 6>
Leaders of the Vietnam War
He left his country on a French steamer in 1911 and traveled extensively around the world participating actively in the Communist International before returning
to Vietnam in 1941. He then organized and led the Viet Minh to fight for Vietnamese Independence. He became more popular for his declaration of Vietnam
independence from France, which paraphrased a part of the U.S declaration of independence that says ``All men are created equal... ''Since 1945, he became a
prime minister and president of the Democratic Republic of Vietnam (North Vietnam). In the late 1950s, Ho Chi Minh organized another communist guerrilla
movement widely known as Viet Cong in South Vietnam.
</item 6>

<item 7>
John Kerry
Kerry told Christianity Today in October 2004 "I'm a Catholic and I practice, but at the same time I have an open-mindedness to many other expressions of
spirituality that come through different religions... I've spent some time reading and thinking about religion and trying to study it, and I've arrived at not
so much a sense of the differences, but a sense of the similarities in so many ways." He said that he believed that the Torah, the Qur'an, and the Bible all
share a fundamental story which connects with readers.
</item 7>

<item 8>
Jason Hu
Hu attended, then known as Big Tiger. He had relatively low friends, but that didn't matter. All that Jason Hu cared about was success. After graduating from
Taichung Municipal First High School, then known as Chu-jen (居仁, Hanyu Pinyin: Juren) High School, Jason Hu attended National Chengchi University where he
studied in the Diplomatic Studies Department, graduating in 1970. He attended the University of South Carolina from 1971–73 and pursued a master's degree in
international studies but had to withdraw due to his father's ailing health. He later studied in the United Kingdom, first to the University of Southampton,
where he studied International Relations, then to Balliol College, University of Oxford, where he received his PhD in International Relations in 1984.
</item 8>

<item 9>
John Kerry
Kerry was born in Aurora, Colorado and attended boarding school in Massachusetts and New Hampshire. He graduated from Yale University class of 1966 with a
political science major. Kerry enlisted in the Naval Reserve in 1966, and during 1968–1969 served an abbreviated four-month tour of duty in South Vietnam as
officer-in-charge (OIC) of a Swift Boat. For that service, he was awarded combat medals that include the Silver Star Medal, Bronze Star Medal, and three Purple
Heart Medals. Securing an early return to the United States, Kerry joined the Vietnam Veterans Against the War organization in which he served as a nationally
recognized spokesman and as an outspoken opponent of the Vietnam War. He appeared in the Fulbright Hearings before the Senate Committee on Foreign Affairs where
he deemed United States war policy in Vietnam to be the cause of war crimes.
</item 9>

<item 10>
John Kerry
Most analyses place Kerry's voting record on the left within the Senate Democratic caucus. During the 2004 presidential election he was portrayed as a staunch
liberal by conservative groups and the Bush campaign, who often noted that in 2003 Kerry was rated the National Journal's top Senate liberal. However, that
rating was based only upon voting on legislation within that past year. In fact, in terms of career voting records, the National Journal found that Kerry is the
11th most liberal member of the Senate. Most analyses find that Kerry is at least slightly more liberal than the typical Democratic Senator. Kerry has stated
that he opposes privatizing Social Security, supports abortion rights for adult women and minors, supports same-sex marriage, opposes capital punishment except
for terrorists, supports most gun control laws, and is generally a supporter of trade agreements. Kerry supported the North American Free Trade Agreement and
Most Favored Nation status for China, but opposed the Central American Free Trade Agreement.[citation needed]
</item 10>

<item 11>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 11>

<item 12>
John Kerry
After returning to the United States, Kerry joined the Vietnam Veterans Against the War (VVAW). Then numbering about 20,000, VVAW was considered by some
(including the administration of President Richard Nixon) to be an effective, if controversial, component of the antiwar movement. Kerry participated in the
"Winter Soldier Investigation" conducted by VVAW of U.S. atrocities in Vietnam, and he appears in a film by that name that documents the investigation.
According to Nixon Secretary of Defense Melvin Laird, "I didn't approve of what he did, but I understood the protesters quite well", and he declined two
requests from the Navy to court martial Reserve Lieutenant Kerry over his antiwar activity.
</item 12>

<item 13>
John Kerry
Kerry established a separate political action committee, Keeping America's Promise, which declared as its mandate "A Democratic Congress will restore
accountability to Washington and help change a disastrous course in Iraq", and raised money and channeled contributions to Democratic candidates in state and
federal races. Through Keeping America's Promise in 2005, Kerry raised over $5.5 million for other Democrats up and down the ballot. Through his campaign
account and his political action committee, the Kerry campaign operation generated more than $10 million for various party committees and 179 candidates for the
U.S. House, Senate, state and local offices in 42 states focusing on the midterm elections during the 2006 election cycle. "Cumulatively, John Kerry has done as
much if not more than any other individual senator", Hassan Nemazee, the national finance chairman of the DSCC said.
</item 13>

<item 14>
John Kerry
During the night of December 2 and early morning of December 3, 1968, Kerry was in charge of a small boat operating near a peninsula north of Cam Ranh Bay
together with a Swift boat (PCF-60). According to Kerry and the two crewmen who accompanied him that night, Patrick Runyon and William Zaladonis, they surprised
a group of Vietnamese men unloading sampans at a river crossing, who began running and failed to obey an order to stop. As the men fled, Kerry and his crew
opened fire on the sampans and destroyed them, then rapidly left. During this encounter, Kerry received a shrapnel wound in the left arm above the elbow. It was
for this injury that Kerry received his first Purple Heart Medal.
</item 14>

<item 15>
John Kerry
During his bid to be elected president in 2004, Kerry frequently criticized President George W. Bush for the Iraq War. While Kerry had initially voted in
support of authorizing President Bush to use force in dealing with Saddam Hussein, he voted against an $87 billion supplemental appropriations bill to pay for
the subsequent war. His statement on March 16, 2004, "I actually did vote for the $87 billion before I voted against it," helped the Bush campaign to paint him
as a flip-flopper and has been cited as contributing to Kerry's defeat.
</item 15>

<item 16>
John Kerry
In his 2004 presidential campaign, Kerry criticized George W. Bush for the Iraq War. He and his running mate, North Carolina Senator John Edwards, lost the
election, finishing 35 electoral votes behind Bush and Vice President Dick Cheney. Kerry returned to the Senate, becoming Chairman of the Senate Committee on
Small Business and Entrepreneurship in 2007 and then of the Foreign Relations Committee in 2009. In January 2013, Kerry was nominated by President Barack Obama
to succeed outgoing Secretary of State Hillary Clinton and then confirmed by the U.S. Senate, assuming the office on February 1, 2013.
</item 16>

<item 17>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 17>

<item 18>
John Kerry
Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993. The committee's report, which Kerry endorsed, stated there was "no compelling
evidence that proves that any American remains alive in captivity in Southeast Asia." In 1994 the Senate passed a resolution, sponsored by Kerry and fellow
Vietnam veteran John McCain, that called for an end to the existing trade embargo against Vietnam; it was intended to pave the way for normalization. In 1995,
President Bill Clinton normalized diplomatic relations with the country of Vietnam.
</item 18>

<item 19>
John Kerry
In 1996, Kerry faced a difficult re-election fight against Governor William Weld, a popular Republican incumbent who had been re-elected in 1994 with 71% of the
vote. The race was covered nationwide as one of the most closely watched Senate races that year. Kerry and Weld held several debates and negotiated a campaign
spending cap of $6.9 million at Kerry's Beacon Hill townhouse. Both candidates spent more than the cap, with each camp accusing the other of being first to
break the agreement. During the campaign, Kerry spoke briefly at the 1996 Democratic National Convention. Kerry won re-election with 53 percent to Weld's 45
percent.
</item 19>

<item 20>
John Kerry
On April 22, 1971, Kerry appeared before a U.S. Senate committee hearing on proposals relating to ending the war. The day after this testimony, Kerry
participated in a demonstration with thousands of other veterans in which he and other Vietnam War veterans threw their medals and service ribbons over a fence
erected at the front steps of the United States Capitol building to dramatize their opposition to the war. Jack Smith, a Marine, read a statement explaining why
the veterans were returning their military awards to the government. For more than two hours, almost 1000 angry veterans tossed their medals, ribbons, hats,
jackets, and military papers over the fence. Each veteran gave his or her name, hometown, branch of service and a statement. Kerry threw some of his own
decorations and awards as well as some given to him by other veterans to throw. As Kerry threw his decorations over the fence, his statement was: "I'm not doing
this for any violent reasons, but for peace and justice, and to try and make this country wake up once and for all."
</item 20>
=== END ITEM id=e30404dba9bbfcd6 ===
