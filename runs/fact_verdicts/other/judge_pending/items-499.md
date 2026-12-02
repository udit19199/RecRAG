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

=== ITEM id=0b9b547ee93330ac ===
Gold sentences and facts:
Sentence 0: Their first video arcade game was 1975 's EVR Race ; a handful of others followed in the next several years , Radar Scope and Donkey Kong being among the most famous of these . The early 1980s saw Nintendo 's video game division ( led by Yokoi ) creating some of its most famous arcade titles . The massively popular Donkey Kong was created in 1981 , with Shigeru Miyamoto as its mastermind , and released in the arcades and on the Atari 2600 , Intellivision , and ColecoVision video game systems ( although Nintendo themselves generally had no involvement with these early console ports ) . This release method would be used on several later Nintendo arcade games of this same period , including the original Mario Bros. ( not to be confused with the later Super Mario Bros . ) In addition to this arcade and dedicated console game activity , Nintendo was testing the consumer handheld video game waters with the Game & Watch .
  Fact 0.0: Nintendo's first video arcade game was EVR Race, released in 1975.
  Fact 0.1: A handful of other arcade games followed Nintendo's first video arcade game in the next several years.
  Fact 0.2: Radar Scope and Donkey Kong were among the most famous of those arcade games.
  Fact 0.3: In the early 1980s, Nintendo's video game division, led by Yokoi, created some of Nintendo's most famous arcade titles.
  Fact 0.4: Donkey Kong was massively popular.
  Fact 0.5: Donkey Kong was created in 1981.
  Fact 0.6: Shigeru Miyamoto was the mastermind behind Donkey Kong.
  Fact 0.7: Donkey Kong was released in the arcades.
  Fact 0.8: Donkey Kong was released on the Atari 2600, Intellivision, and ColecoVision video game systems.
  Fact 0.9: Nintendo themselves generally had no involvement with the early console ports of Donkey Kong.
  Fact 0.10: The release method used for Donkey Kong, arcade plus console, was used on several later Nintendo arcade games of the same period.
  Fact 0.11: The original Mario Bros. was one of these later Nintendo arcade games, and it is not to be confused with the later Super Mario Bros.
  Fact 0.12: Alongside its arcade and dedicated console game activity, Nintendo was testing the consumer handheld video game market with the Game & Watch.
Sentence 1: In 1972 , the first commercially available video game console , the Magnavox Odyssey , had a light gun accessory , the Shooting Gallery . This was the first involvement of Nintendo in video games . According to Martin Picard in the International Journal of Computer Game Research : `` in 1971 , Nintendo had -- even before the marketing of the first home console in the United States -- an alliance with the American pioneer Magnavox to develop and produce optoelectronic guns for the Odyssey ( released in 1972 ) , since it was similar to what Nintendo was able to offer in the Japanese toy market in 1970s '' .
  Fact 1.0: The Magnavox Odyssey was the first commercially available video game console, and it was released in 1972.
  Fact 1.1: In 1972, the Magnavox Odyssey had a light gun accessory called the Shooting Gallery.
  Fact 1.2: The Shooting Gallery was the first involvement of Nintendo in video games.
  Fact 1.3: According to Martin Picard in the International Journal of Computer Game Research, in 1971 Nintendo had an alliance with the American pioneer Magnavox.
  Fact 1.4: The alliance was formed even before the marketing of the first home console in the United States.
  Fact 1.5: The alliance was to develop and produce optoelectronic guns for the Odyssey.
  Fact 1.6: The Odyssey was released in 1972.
  Fact 1.7: The alliance existed because Nintendo was able to offer something similar in the Japanese toy market in the 1970s.

Retrieved items:
<item 1>
History of Nintendo
The Nintendo Entertainment System ( NES ) , released in 1985 , is one of the most popular consoles of all time . Nintendo was determined not to make the same
mistakes in the US that Atari had . Because of massive influxes of games that were regarded as some of the worst ever created , gaming had almost completely
died out in America . Nintendo decided that to avoid facing the same problems , they would only allow games that received their `` Seal of Quality '' to be sold
for the Famicom . In 1985 , Nintendo announced that they were releasing the Famicom worldwide with a different design under the name the Nintendo Entertainment
System ( NES ) . They used a creative tactic to counter the bad view that the media was giving on video games , and released the NES with R.O.B. units that
connected to the console and were synchronised to the games . To ensure the localization of the highest - quality games by third - party developers , Nintendo
of America limited the number of game titles third - party developers could release in a single year to five .
</item 1>

<item 2>
History of Nintendo
It was followed by a licensed television adaption named The Super Mario Bros. Super Show ! , which was released by DIC Entertainment and Viacom Enterprises in
that year to capitalise on the game 's immense popularity . The Super Famicom was released in Japan on November 21 , 1990 . The system 's launch was widely
successful , and the Super Famicom was sold out across Japan within three days , selling 1.6 million units by June 1991 . In August 1991 , the Super Famicom was
launched in the US under the name `` Super Nintendo Entertainment System '' ( SNES ) , followed by Europe in 1992 . The Super Nintendo Entertainment System
followed in the steps of its predecessor , with high technical specifications for its era . The controller of the SNES had also improved over that of the NES ,
as it now had rounded edges and four new buttons , a standard which is evident on many modern controllers today . The original North American SNES , c. 1991
Nintendo had also begun development on a CD - ROM attachment for the SNES / Super Famicom .
</item 2>

<item 3>
History of Nintendo
The massively popular Donkey Kong was created in 1981 , with Shigeru Miyamoto as its mastermind , and released in the arcades and on the Atari 2600 ,
Intellivision , and ColecoVision video game systems ( although Nintendo themselves generally had no involvement with these early console ports ) . This release
method would be used on several later Nintendo arcade games of this same period , including the original Mario Bros. ( not to be confused with the later Super
Mario Bros . ) In addition to this arcade and dedicated console game activity , Nintendo was testing the consumer handheld video game waters with the Game &
Watch . Game & Watch and Nintendo Entertainment system ( edit ) Main articles : Game & Watch , Nintendo Entertainment System , and History of the Nintendo
Entertainment System Game & Watch or G&W is a line of handheld electronic games produced by Nintendo from 1980 to 1991 . Created by game designer Gunpei Yokoi ,
each Game & Watch features a single game to be played on an LCD screen in addition to a clock and / or an alarm . It was the earliest Nintendo product to garner
major success , with 43.4 million units sold worldwide .
</item 3>

<item 4>
History of Nintendo
Contents ( hide ) 1 Origin 2 1889 -- 1965 : As a card company 3 1966 -- 1972 : Toy company and new ventures 4 1972 -- present : Electronic games 4.1 Color TV -
Game 6 4.2 Game & Watch and Nintendo Entertainment System 4.3 Game Boy and Super NES 4.4 Nintendo 64 and Game Boy Color 4.5 Game Boy Advance and GameCube 4.6
Nintendo DS and Wii 4.7 Nintendo 3DS , Wii U , and Nintendo Switch 5 References 6 Further reading 7 External links Origin ( edit ) Nintendo poster from late
Meiji Era Nintendo started out as a small Japanese company , founded by Fusajiro Yamauchi on September 23 , 1889 , as Nintendo Koppai . Based in Kyoto , Japan ,
the business produced and marketed Hanafuda cards . The name `` Nintendo '' is commonly assumed to mean `` leave luck to heaven '' , but there are no historical
records to validate this assumption .
</item 4>

<item 5>
History of Nintendo
This was the first involvement of Nintendo in video games . According to Martin Picard in the International Journal of Computer Game Research : `` in 1971 ,
Nintendo had -- even before the marketing of the first home console in the United States -- an alliance with the American pioneer Magnavox to develop and
produce optoelectronic guns for the Odyssey ( released in 1972 ) , since it was similar to what Nintendo was able to offer in the Japanese toy market in 1970s
'' . In 1973 , its focus shifted to family entertainment venues with the Laser Clay Shooting System , using the same light gun technology used in Nintendo 's
Kousenjuu series of toys , and set up in abandoned bowling alleys . Following some success , Nintendo developed several more light gun machines for the emerging
arcade scene . While the Laser Clay Shooting System ranges had to be shut down following excessive costs , Nintendo had found a new market . In 1974 , Nintendo
secured the rights to distribute the Magnavox Odyssey video game console in Japan .
</item 5>

<item 6>
History of Nintendo
During this period , Nintendo rekindled their desire to release the Famicom ( Or Nintendo Entertainment System ) in the US . Since the company had very little
experience with the US market , they had previously attempted to contract with Atari for the system 's distribution in 1983 . However , a fiasco involving
Coleco and Donkey Kong soured the relationship between the two during the negotiations , and Atari refused to back Nintendo 's console . In 1983 - 1985 , a
large scale recession in video game sales hit the market which amounted to a 97 % decrease primarily in the North American area . The recession known as the ``
video game crash of 1983 '' was caused by a few main factors including the flooding of the console market , competition of home computers , inflation , and loss
of publishing control . The video game crash of 1983 soon took out not only Atari , but the vast majority of the American market itself . Over time , dominance
in the market shifted from America to Japan . Nintendo began exporting to America and had virtually only one major competitor in the market , Sega , which was
another Japanese company .
</item 6>

<item 7>
History of Nintendo
The New York Times . Retrieved 17 December 2014 . Jump up ^ History of Nintendo - Toys & Arcades ( 1969 - 1982 ) Archived 2010 - 03 - 29 at the Wayback Machine
. ( archived ) , Nintendo Land Jump up ^ Voskuil , Erik ( 20 February 2011 ) . `` Nintendo Light - beam games Kôsenjû SP and Kôsenjû Custom ( 光線 銃 SP , 光線 銃
カスタム 1970 - 1976 ) '' . Before Mario . Retrieved 17 December 2014 . Jump up ^ Voskuil , Erik ( 1 February 2014 ) . `` What does the Nintendo Ele - conga sound
like ? '' . Before Mario . Retrieved 17 December 2014 . Jump up ^ The Ten Greatest Years in Gaming Archived 2008 - 04 - 19 at the Wayback Machine.
</item 7>

<item 8>
History of Nintendo
The first issue published was the July / August edition , which spotlighted the NES game Super Mario Bros. 2 . Nintendo Power has since ceased publication with
its December 2012 edition . Game Boy and Super NES ( edit ) Main articles : Game Boy and Super Nintendo Entertainment System The original Game Boy In 1989 ,
Nintendo ( which had seen a large amount of success from the Game & Watch ) released the Game Boy ( both created by Gunpei Yokoi ) , along with the accompanying
game Tetris . Due to the price , the game and its durability ( unlike the prior Microvision from Milton Bradley Company , which was prone to static and screen
rot ) , the Game Boy line sold extremely well , eventually amassing sales of 118 million units . Later , Super Mario Land was also released for the Game Boy ,
which sold 14 million copies worldwide . 1989 was also the year that Nintendo announced a sequel to the Famicom , to be called the Super Famicom . The last
major first - party game for the NES , Super Mario Bros. 3 , was released in early 1990 , and went on to sell over 18 million units .
</item 8>

<item 9>
History of Nintendo
These devices had a much higher novelty value than traditional toys , allowing Nintendo to charge a higher price margin for each product . Yokoi went on to
develop many other toys , including the Ten Billion Barrel puzzle , a baseball throwing machine called the Ultra Machine , and a Love Tester . Another invention
of his , in collaboration with Masayuki Uemura from Sharp , was the Nintendo Beam Gun Game , the precursor to the NES Zapper ( which was used in games like Duck
Hunt . ) . Nintendo released the first solar - powered light gun , the Nintendo Beam Gun , in 1970 ; this was the first commercially available light - gun for
home use , produced in partnership with Sharp . In 1972 , Nintendo released the Ele - Conga , one of the first programmable drum machines . It could play
pre-programmed rhythms from disc - shaped punch cards , which could be altered or programmed by the user , to play different patterns . 1972 -- present :
electronic games ( edit ) In 1972 , the first commercially available video game console , the Magnavox Odyssey , had a light gun accessory , the Shooting
Gallery . This was the first involvement of Nintendo in video games .
</item 9>

<item 10>
History of Nintendo
History of Nintendo - wikipedia History of Nintendo Jump to : navigation , search This article needs additional citations for verification . Please help improve
this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( November 2006 ) ( Learn how and when to remove this
template message ) The history of Nintendo traces back to 1889 , when it was founded to produce handmade hanafuda cards . Nintendo Co. , Ltd. ( 任天堂 株式 会社 ,
Nintendō kabushikigaisha ) is a Japanese multinational consumer electronics company headquartered in Kyoto , Japan . It eventually became one of the most
prominent figures in today 's video game industry , being the world 's largest video game company by revenue .
</item 10>

<item 11>
History of Nintendo
Color TV - game 6 ( edit ) Main article : Color TV Game Nintendo 's first video game system , the Color TV Game 6 Nintendo at this time saw how successful video
games were and began to dabble in them . Their first step in that field was to secure the rights to distribute the Magnavox Odyssey in Japan in 1975 . At the
time , home video game consoles were extremely rare -- even the seminal Atari Pong console had yet to be produced . After experiencing reasonable success at
this , Nintendo began developing its own video games , both for home and for arcades . In the 1970s , Mitsubishi Electric proposed joint development of `` Color
TV Game Machine '' . In 1977 , they released `` Color TV Game 6 '' and `` Color TV Game 15 '' ( 6 and 15 indicates the number of games ) . Their first video
arcade game was 1975 's EVR Race ; a handful of others followed in the next several years , Radar Scope and Donkey Kong being among the most famous of these .
The early 1980s saw Nintendo 's video game division ( led by Yokoi ) creating some of its most famous arcade titles .
</item 11>

<item 12>
History of Nintendo
System PlayChoice - 10 Super Famicom Box Nintendo Super System Peripherals Add - ons 3D System Data Recorder Disk System Satellaview Super NES CD - ROM (
unreleased ) Super Game Boy Game Boy Camera Game Boy Printer 64DD Rumble Pak e-Reader Game Boy Player Connectivity NES Four Score NES Satellite Game Link Cable
GCN - GBA Link Cable Controllers Family BASIC NES Advantage NES Zapper Power Pad R.O.B. Speedboard SNES Mouse Super Scope Nintendo 64 controller GameCube
controller WaveBird Wireless Wii Balance Board Wii Remote Classic Controller MotionPlus Wii Zapper Third - party accessories Wii Speak Wii U GamePad Wii U Pro
Controller Joy - Con Networking Family Computer Network System Teleplay Modem XBAND Satellaview Nintendo Wi - Fi USB Connector Other Nintendo Power Nintendo DS
& DSi Browser Amiibo Technology Media NES Game Pak SNES Game Pak N64 Game Pak Game Boy Advance Video Nintendo optical discs Nintendo game card Processors 2A03
PPU 5A22 S - APU GSU RCP Gekko Broadway Hollywood PICA200 Espresso Erista List of products Nintendo franchises Mario Super Mario Mario Kart Mario Party Dr.
</item 12>

<item 13>
Founded in Kyoto in 1889 making hanafuda cards, Nintendo evolved through toys and arcade games into a global gaming company, with landmark systems including the
NES, Game Boy, SNES, Wii and Switch. The Mega Drive sold about 40 million units, below SNES sales. Wii U launched in 2012 with an innovative touchscreen
controller; the portable-focused Switch followed in 2017. Leadership passed from Hiroshi Yamauchi to Satoru Iwata, then Tatsum
</item 13>

<item 14>
History of Nintendo
v. Nintendo of America Inc . Lewis Galoob Toys , Inc. v. Nintendo of America , Inc . Universal City Studios , Inc. v. Nintendo Co. , Ltd . Related History
Development teams Characters My Nintendo Nintendo Australia Marketing Nintendo Power Line Nintendo Selects Nintendo Space World Symphonic Legends -- Music from
Nintendo Billy Berghammer Fusajiro Yamauchi Nintendo development teams Divisions Entertainment Planning & Development European Research & Development Network
Service Database Platform Technology Development Software Technology Subsidiaries 1 - UP Studio Monolith Soft Nd Cube Retro Studios iQue Affiliated Creatures
Inc .
</item 14>

<item 15>
Founded in Kyoto in 1889 by Fusajiro Yamauchi, Nintendo began making handmade Hanafuda playing cards. Under Hiroshi Yamauchi, it expanded into toys and other
businesses, ultimately focusing on toys after several ventures failed. Gunpei Yokoi’s inventive electronic toys helped lead Nintendo toward video games. From
arcade hits such as Donkey Kong, it grew into a global gaming company with Game & Watch, the Famicom/NES, Game Boy, and Super NES. Later
</item 15>

<item 16>
History of Nintendo
In 1982 , Nintendo developed a prototype system dubbed the `` Advanced Video System '' ( or AVS for short ) and had controllers much like the NES . There were
accessories such as a tape drive , a joystick and a lightgun , and along with all of that , the system was made of a computer , much like the Atari 400 ,
Commodore Vic - 20 and Commodore 64 . It was never released and is on display at the Nintendo World Store in New York . In July 1983 , Nintendo released the
Famicom ( Family Computer ) system in Japan , which was its first attempt at a cartridge - based video game console . The system sold over 500,000 units within
two months at a price around $100 USD . However , after a few months of favorable sales , Nintendo received complaints that some Famicom consoles would freeze
when the player attempted to play certain games . The fault was found in a malfunctioning chip and Nintendo decided to recall all Famicom units that were
currently on store shelves , which ultimately cost them approximately half a million USD .
</item 16>

<item 17>
History of Nintendo
Nintendo now began to experiment in other areas of business using the newly injected capital . During the period of time between 1963 and 1968 , Nintendo set up
a taxi company , `` love hotel '' chain , food company ( trying to sell instant rice , similar to instant noodles ) and several other things ( including a
vacuum cleaner , Chiritory , which later appeared as a two - player game in WarioWare , Inc. : Mega Microgame $ in 2003 ) . All these ventures eventually failed
, except toymaking , where they had some earlier experience from selling playing cards . In 1964 , while Japan was experiencing an economic boom due to the
Tokyo Olympics , the playing card business reached its saturation point . Japanese households stopped buying playing cards , and the price of Nintendo stock
fell from 900 yen to 60 yen . In 1965 , Nintendo hired Gunpei Yokoi as a maintenance engineer for the assembly line . However , Yokoi soon became famous for
much more than his ability to repair conveyor belts .
</item 17>

<item 18>
Founded in Kyoto in 1889, Nintendo began by making handmade hanafuda playing cards. The Japanese company later became a major force in the video game industry
and, according to the text, the world’s largest video game company by revenue. The article notes that it needs additional citations.
</item 18>

<item 19>
History of Nintendo
Chronology of Nintendo Video Games ( 1988 - 1989 ) . N.p. , n.d. Web . 07 Aug. 2015 . Jump up ^ Craig Glenday , ed. ( 2008 ) . Guinness World Records Gamer 's
Edition 2008 . Guinness World Records . section coauthored by Oli Welsh . Guinness World Records Limited . p. 110 . ISBN 978 - 1 - 904994 - 20 - 6 . Jump up ^
Shapiro , Eben ( 1 June 1991 ) . `` Nintendo Goal : Bigger - Game Hunters '' . The New York Times . Retrieved 17 December 2014 . Jump up ^ `` History Corporate
'' . Nintendo . Retrieved 18 December 2014 . Jump up ^ Retro Gamer staff ( 2013 ) . `` Sonic Boom : The Success Story of Sonic the Hedgehog '' . Retro Gamer --
The Mega Drive Book . London , UK : Imagine Publishing : 31 .
</item 19>

<item 20>
History of Nintendo
Konami , the first third - party company that was allowed to make cartridges for the Famicom , would later circumvent this rule by creating a spinoff company ,
Ultra Games , to release additional games in a single year . Other manufacturers soon employed the same tactic . Also in 1985 , Super Mario Bros. was released
for the Famicom in Japan and became a large success . Nintendo test marketed the Nintendo Entertainment System in the New York area on October 18 , 1985 . They
expanded the test to Los Angeles in February 1986 , followed by tests in Chicago and San Francisco . They would go national by the end of 1986 , along with 15
games , sold separately . In the US and Canada , it outsold its competitors by a wide margin . This was also the year that Metroid and Super Mario Bros. 2 ( the
Japanese version ) were released . In 1987 , The Legend of Zelda was released to much critical acclaim . In 1988 , Nintendo of America unveiled Nintendo Power ,
a monthly news and strategy magazine from Nintendo that served to advertise new games .
</item 20>
=== END ITEM id=0b9b547ee93330ac ===

=== ITEM id=e447c7d4ef80a668 ===
Gold sentences and facts:
Sentence 0: Icehouse pieces, or Icehouse Pyramids, Treehouse pieces, Treehouse Pyramids and officially Looney Pyramids, are nestable and stackable pyramid-shaped gaming pieces and a game system.
  Fact 0.0: Icehouse pieces are also called Icehouse Pyramids.
  Fact 0.1: Treehouse pieces are also called Treehouse Pyramids.
  Fact 0.2: Icehouse pieces, Icehouse Pyramids, Treehouse pieces, and Treehouse Pyramids are officially called Looney Pyramids.
  Fact 0.3: Icehouse pieces, Icehouse Pyramids, Treehouse pieces, Treehouse Pyramids, and Looney Pyramids are nestable pyramid-shaped gaming pieces.
  Fact 0.4: Icehouse pieces, Icehouse Pyramids, Treehouse pieces, Treehouse Pyramids, and Looney Pyramids are stackable pyramid-shaped gaming pieces.
  Fact 0.5: Icehouse pieces, Icehouse Pyramids, Treehouse pieces, Treehouse Pyramids, and Looney Pyramids are a game system.
Sentence 1:  The game system was invented by Andrew Looney and John Cooper in 1987, originally for use in the game of Icehouse.
  Fact 1.0: The Looney Pyramids game system was invented by Andrew Looney.
  Fact 1.1: The Looney Pyramids game system was invented by John Cooper.
  Fact 1.2: The Looney Pyramids game system was invented in 1987.
  Fact 1.3: The Looney Pyramids game system was originally for use in the game of Icehouse.
Sentence 2:  In 1998, "Kill Doctor Lucky" won the Origins Award for "Best Abstract Board Game of 1997".
  Fact 2.0: "Kill Doctor Lucky" won the Origins Award in 1998.
  Fact 2.1: "Kill Doctor Lucky" won the Origins Award for "Best Abstract Board Game of 1997".

Retrieved items:
<item 1>
Icehouse’s 1985 album *Boxes*, composed by Iva Davies and Robert Kretschmer for Graeme Murphy’s Sydney Dance Company ballet, premiered at the Sydney Opera House
and was issued in the US as *Sydney Dance Company*. Its single “No Promises” reached #30 in Australia; two album tracks later appeared on *Measure for Measure*.
Earlier Flowers/Icehouse singles included “Can’t Help Myself” (#10), “We Can Get Together” (#16),
</item 1>

<item 2>
Homeworld (Relic/Sierra, 1999) is a 3D space RTS about Kushan survivors reclaiming Hiigara; fleets persist across missions. Board-game designer Francis Tresham
founded Hartland Trefoil, created Civilization and 1829, and influenced Sid Meier games. Plaid Hat Games, founded by Colby Dauch in 2009, launched Summoner
Wars. Big Fish’s Mystery Case Files: Dire Grove (sixth entry) and Escape from
</item 2>

<item 3>
Treehouse (game)
Treehouse is a game in which players try to get their configuration of Icehouse pieces to match the central configuration, shared by all players.

 The rolling of the special "Treehouse Die" tells the player what kind of move to make to change his own or the central configuration, and then he does so to
best move towards the goal.
</item 3>

<item 4>
Can't Help Myself
"Can't Help Myself" is the first single released by the Australian synthpop/rock band Flowers, later known as Icehouse.

 It was released in May 1980 as a 7" vinyl single on independent label, Regular Records, five months ahead of debut album "Icehouse".

 A 10" vinyl single was released in July and had a cover depicting individual images of band members diagonally across the band's name and the single's title
(see infobox at right middle).

 It peaked at #10 on the Australian Singles Charts.
</item 4>

<item 5>
Kill Doctor Lucky
Kill Doctor Lucky is a humorous board game designed by James Ernest and released in 1996 by Cheapass Games.

 In 1998, "Kill Doctor Lucky" won the Origins Award for "Best Abstract Board Game of 1997".
</item 5>

<item 6>
Hidden Expedition
Hidden Expedition is a series of single player hidden object casual games developed by the internal studios of Big Fish Games for the first five installments
(using Big Fish Games Framework as the engine, and with the help of Flood Light Games in the 5th game), and by Eipix Entertainment for all subsequent
installments.

 As of September 2017, a total of fifteen games in the series have been released.

 The Hidden Expedition series marks the second major hidden object game brand from Big Fish Games.

 The second game in the series, "Hidden Expedition: Everest", would go on to be the first game Big Fish released to the iPhone.
</item 6>

<item 7>
No Promises (Icehouse song)
"No Promises" is the first single released by Australian band, Icehouse from the band's 1986 album, "Measure for Measure" and was released in November 1985 on
Regular Records as 7" Vinyl Single and 12" Vinyl Single formats.

 It was also released in the UK and Europe by Chrysalis Records again on 7" and 12" formats but with different track listings.

 It was subsequently released in the US by Chrysalis on 7" and 12" formats, again with different track listings.

 It peaked at #30 on the Australian singles charts.

 A remix version by [love] tatto was released on the Icehouse album "Meltdown" in 2002.
</item 7>

<item 8>
Icehouse pieces
Icehouse pieces, or Icehouse Pyramids, Treehouse pieces, Treehouse Pyramids and officially Looney Pyramids, are nestable and stackable pyramid-shaped gaming
pieces and a game system.

 The game system was invented by Andrew Looney and John Cooper in 1987, originally for use in the game of Icehouse.
</item 8>

<item 9>
First Kill
First Kill is a 2001 Dutch documentary film that revolves around the psychology of war.

 Important turning points in the Vietnam War are used to illustrate the effect of war on body and mind.

 The documentary consists of interviews with Michael Herr and several Vietnam veterans.

 The depth of the interviews provides insight into the feelings that accompany violence, fear, hate, seduction and pleasure.
</item 9>

<item 10>
We Can Get Together
"We Can Get Together" is the second single released by the Australian rock band Flowers, later known as Icehouse.

 It was released in October 1980, on the independent label Regular Records from their first album, "Icehouse", two weeks before the album itself was released.

 It peaked at #16 on the Australian Kent Music Report Singles Charts.
</item 10>

<item 11>
Icehouse pyramids are stackable game pieces invented by Andrew Looney and John Cooper in 1987; Treehouse uses a die to guide moves matching players’
configurations to a shared one. Awithlaknannai Mosona is a Zuni Alquerque-related capture game documented in 1907. Alhambra (2003) is Dirk Henn’s Arabian-themed
tile game. Brunei’s Pasang scores captured tokens; Punjab’s Sher-bakar is a tiger hunt
</item 11>

<item 12>
Boxes (Icehouse album)
Boxes is a soundtrack album by Australian band Icehouse, released by Festival Records / Chrysalis Records in November 1985.

 The work was originally conceived by its composers, Iva Davies and Robert Kretschmer, in collaboration with choreographer Graeme Murphy of the Sydney Dance
Company for performance as the ballet "Boxes".

 The first live performance of "Boxes" was given by the Sydney Dance Company together with Davies and Kretschmer of Icehouse and guest percussionist Masaki
Tanazawa in the Opera Theatre of the Sydney Opera House on 7 November 1985.

 "Boxes" was released in the US under the name Sydney Dance Company.

 The single "No Promises" was released as a 12" in November and a cassingle in December on Regular Records for Australian and New Zealand markets, it contained
other tracks from "Boxes"; two tracks from "Boxes" were later released on their next studio album "Measure for Measure" in April 1986.
</item 12>

<item 13>
The Hunter (EP)
The Hunter is the first EP (and follow up to the 2010 solo album "The Boxer") by Kele Okereke (under the professional name Kele), lead singer and rhythm
guitarist of the British rock band Bloc Party.

 It was released on 7 November 2011 by Wichita Recordings in the UK, set back a week from the original release date, and 3 days earlier on 4 November 2011 by
Wichita Recordings and Liberator Music in Australia.

 The first single released from the EP was "What Did I Do?

", which features guest vocals from Lucy Taylor.

 The music video was released on 13 September 2011, with the song released as a digital single in Japan 10 days later.
</item 13>

<item 14>
Tender Loving Care (video game)
Tender Loving Care is an interactive movie originally released in 1998 by Aftermath Media.

 It is a psychological thriller starring Michael Esposito, Beth Tegarden, and John Hurt as Dr. Turner.

 It was written and directed by David Wheeler and produced by Rob Landeros, who also designed the interactive features.

 The game was originally produced with the intention of releasing the game under the Trilobyte label, but Landeros was fired from the company before it was
released.

 "Tender Loving Care" was later released under Landeros's new company, Aftermath Media, on CD-ROM, with the option for users to watch the movie as a
feature-length film as opposed to interacting with the game.

 In October 2012 the game was re-released under the Trilobyte Games label on the Apple iOS platform.

 the game is based on the 1984 novel of the same name by Andrew Neiderman
</item 14>

<item 15>
The entries cover games across several eras and genres: Japan-only 1989 Famicom game *A Week of Garfield*, based on the comic; *Kill Doctor Lucky*, a humorous
1996 board game that won a 1997 Origins Award; Sid Sackson’s dice-risk racing game *Can’t Stop* (1980; reprinted 2007, iOS 2012); 2003 light war game *Attack!*,
also an Origins Award winner; the luck-based
</item 15>

<item 16>
El Mark
El Mark is a B-side EP recording released by the band Glassjaw in 2005 exclusively on iTunes.

 It consists of two previously released UK B-Sides (from the Cosmopolitan Bloodloss single) and a new previously unreleased track, entitled "Oxycodone".

 The track "The Number No Good Things Come Of" features Daryl Palumbo as the only Glassjaw member, Ross Robinson plays piano and Shannon Larkin is on drums.

 It is also the last Glassjaw release to feature Todd Weinstock.
</item 16>

<item 17>
Kolejka (game)
Kolejka ( ; Polish for "queue" or "line (of people)") is a board game designed by Karol Madaj and launched in February 2011 by Poland's Institute of National
Remembrance.

 It was designed to teach young generations about the hardships under communism (1945–1989), particularly the difficulty of acquiring consumer goods in the
shortage economy.

 The game has been described as inspired by "Monopoly".
</item 17>

<item 18>
God Loves, Man Kills (album)
God Loves, Man Kills was One King Down's second release but first full-length album.

 It was released on December 8, 1998, through Equal Vision Records.

 Featuring new singer Jon Peters (who would eventually be replaced by original One King Down vocalist, Rob Fusco, this record saw One King Down attempt to merge
funk and skiffle into their sound.

 The results received mixed reactions.
</item 18>

<item 19>
Icehouse (song)
"Icehouse" is a song by the Australian rock band Flowers.

 It was released as a single in Europe in 1982 by Chrysalis Records from the band's first album, "Icehouse", after the band changed its name to Icehouse.

 In the United States, the song peaked at number 28 on the "Billboard" Top Tracks chart in 1981.
</item 19>

<item 20>
Love in Motion (song)
"Love in Motion" is the first new material released by the Australian rock synthpop band Icehouse as a 7" vinyl single-only in October 1981 on Regular Records
for the Australian market.

 The band had been known as Flowers until 27 June 1981 after which they changed their name to Icehouse, they had signed to Chrysalis Records and most of
Flowers' material was released under the new name into Europe, UK and US markets.

 "Love in Motion" peaked at #10 on the Australian singles charts.

 The B-side, "Goodnight, Mr. Matthews" was included on the 1982 album "Primitive Man" with "Love in Motion" included on the Chrysalis Records US / European
versions of the album, the UK 1983 version of the album was re-titled "Love in Motion".
</item 20>
=== END ITEM id=e447c7d4ef80a668 ===

=== ITEM id=285f6d1e02e447a6 ===
Gold sentences and facts:
Sentence 0: Dual - Parent Family - USDA Average Spending per Child ( not the basic cost of raising ) Age of Child Housing Food Transport . Clothing Health Child Care / Education Misc . Total Before - tax income : Less than $59,410 ( Average = $38,000 ) 0 to 2 2,990 1,160 1,170 640 630 2,040 420 9,050 3 to 5 2,990 1,260 1,230 500 590 1,910 620 9,100 6 to 8 2,990 1,710 1,350 570 660 1,290 630 8,760 9 to 11 2,990 1,970 1,350 580 710 1,910 630 9,520 12 to 14 2,990 2,130 1,480 690 1,090 1,110 700 9,960 15 to 17 2,990 2,120 1,630 730 1,010 1,290 580 9,970 Total 53,820 31,050 24,630 11,130 14,070 23,640 10,740 169,080 Before - tax income : $59,410 to $102,870 ( Average = $79,940 ) 0 to 2 3,920 1,405 1,690 760 850 2,860 890 12,370 3 to 5 3,920 1,490 1,740 610 800 2,740 1,090 12,390 6 to 8 3,920 2,100 1,860 680 940 1,680 1,110 12,290 9 to 11 3,920 2,400 1,870 710 1,000 2,110 1,100 13,110 12 to 14 3,920 2,580 1,990 840 1,410 1,910 1,170 13,820 15 to 17 3,920 2,570 2,150 900 1,330 2,400 1,050 14,320 Total 70,560 37,620 33,900 13,500 18,990 41,100 19,230 234,900 Before - tax income : More than $102,870 ( Average = $180,040 ) 0 to 2 7,100 1,900 2,550 1,050 980 5,090 1,790 20,460 3 to 5 7,100 2,000 2,610 880 930 4,970 1,990 20,480 6 to 8 7,100 2,630 2,730 970 1,080 3,910 2,000 20,420 9 to 11 7,100 2,980 2,730 1,010 1,150 4,350 2,000 21,320 12 to 14 7,100 3,190 2,860 1,170 1,610 4,700 2,070 22,700 15 to 17 7,100 3,180 3,020 1,280 1,520 6,460 1,950 24,510 Total 127,800 47,640 49,500 19,080 21,810 88,440 35,400 389,670
  Fact 0.0: The table gives USDA average spending per child for dual-parent families, not the basic cost of raising a child
  Fact 0.1: Spending categories are housing, food, transport, clothing, health, child care and education, miscellaneous, and total
  Fact 0.2: Dual-parent families with before-tax income under $59,410 have an average before-tax income of $38,000
  Fact 0.3: Dual-parent families with before-tax income under $59,410 and a child aged 0 to 2 spend $2,990 on housing, $1,160 on food, $1,170 on transport, $640 on clothing, $630 on health, $2,040 on child care and education, $420 on miscellaneous, totaling $9,050
  Fact 0.4: Dual-parent families with before-tax income under $59,410 and a child aged 3 to 5 spend $2,990 on housing, $1,260 on food, $1,230 on transport, $500 on clothing, $590 on health, $1,910 on child care and education, $620 on miscellaneous, totaling $9,100
  Fact 0.5: Dual-parent families with before-tax income under $59,410 and a child aged 6 to 8 spend $2,990 on housing, $1,710 on food, $1,350 on transport, $570 on clothing, $660 on health, $1,290 on child care and education, $630 on miscellaneous, totaling $8,760
  Fact 0.6: Dual-parent families with before-tax income under $59,410 and a child aged 9 to 11 spend $2,990 on housing, $1,970 on food, $1,350 on transport, $580 on clothing, $710 on health, $1,910 on child care and education, $630 on miscellaneous, totaling $9,520
  Fact 0.7: Dual-parent families with before-tax income under $59,410 and a child aged 12 to 14 spend $2,990 on housing, $2,130 on food, $1,480 on transport, $690 on clothing, $1,090 on health, $1,110 on child care and education, $700 on miscellaneous, totaling $9,960
  Fact 0.8: Dual-parent families with before-tax income under $59,410 and a child aged 15 to 17 spend $2,990 on housing, $2,120 on food, $1,630 on transport, $730 on clothing, $1,010 on health, $1,290 on child care and education, $580 on miscellaneous, totaling $9,970
  Fact 0.9: Dual-parent families with before-tax income under $59,410 have totals across all age groups of $53,820 housing, $31,050 food, $24,630 transport, $11,130 clothing, $14,070 health, $23,640 child care and education, $10,740 miscellaneous, and $169,080 overall
  Fact 0.10: Dual-parent families with before-tax income of $59,410 to $102,870 have an average before-tax income of $79,940
  Fact 0.11: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 0 to 2 spend $3,920 on housing, $1,405 on food, $1,690 on transport, $760 on clothing, $850 on health, $2,860 on child care and education, $890 on miscellaneous, totaling $12,370
  Fact 0.12: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 3 to 5 spend $3,920 on housing, $1,490 on food, $1,740 on transport, $610 on clothing, $800 on health, $2,740 on child care and education, $1,090 on miscellaneous, totaling $12,390
  Fact 0.13: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 6 to 8 spend $3,920 on housing, $2,100 on food, $1,860 on transport, $680 on clothing, $940 on health, $1,680 on child care and education, $1,110 on miscellaneous, totaling $12,290
  Fact 0.14: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 9 to 11 spend $3,920 on housing, $2,400 on food, $1,870 on transport, $710 on clothing, $1,000 on health, $2,110 on child care and education, $1,100 on miscellaneous, totaling $13,110
  Fact 0.15: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 12 to 14 spend $3,920 on housing, $2,580 on food, $1,990 on transport, $840 on clothing, $1,410 on health, $1,910 on child care and education, $1,170 on miscellaneous, totaling $13,820
  Fact 0.16: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 15 to 17 spend $3,920 on housing, $2,570 on food, $2,150 on transport, $900 on clothing, $1,330 on health, $2,400 on child care and education, $1,050 on miscellaneous, totaling $14,320
  Fact 0.17: Dual-parent families with before-tax income of $59,410 to $102,870 have totals across all age groups of $70,560 housing, $37,620 food, $33,900 transport, $13,500 clothing, $18,990 health, $41,100 child care and education, $19,230 miscellaneous, and $234,900 overall
  Fact 0.18: Dual-parent families with before-tax income over $102,870 have an average before-tax income of $180,040
  Fact 0.19: Dual-parent families with before-tax income over $102,870 and a child aged 0 to 2 spend $7,100 on housing, $1,900 on food, $2,550 on transport, $1,050 on clothing, $980 on health, $5,090 on child care and education, $1,790 on miscellaneous, totaling $20,460
  Fact 0.20: Dual-parent families with before-tax income over $102,870 and a child aged 3 to 5 spend $7,100 on housing, $2,000 on food, $2,610 on transport, $880 on clothing, $930 on health, $4,970 on child care and education, $1,990 on miscellaneous, totaling $20,480
  Fact 0.21: Dual-parent families with before-tax income over $102,870 and a child aged 6 to 8 spend $7,100 on housing, $2,630 on food, $2,730 on transport, $970 on clothing, $1,080 on health, $3,910 on child care and education, $2,000 on miscellaneous, totaling $20,420
  Fact 0.22: Dual-parent families with before-tax income over $102,870 and a child aged 9 to 11 spend $7,100 on housing, $2,980 on food, $2,730 on transport, $1,010 on clothing, $1,150 on health, $4,350 on child care and education, $2,000 on miscellaneous, totaling $21,320
  Fact 0.23: Dual-parent families with before-tax income over $102,870 and a child aged 12 to 14 spend $7,100 on housing, $3,190 on food, $2,860 on transport, $1,170 on clothing, $1,610 on health, $4,700 on child care and education, $2,070 on miscellaneous, totaling $22,700
  Fact 0.24: Dual-parent families with before-tax income over $102,870 and a child aged 15 to 17 spend $7,100 on housing, $3,180 on food, $3,020 on transport, $1,280 on clothing, $1,520 on health, $6,460 on child care and education, $1,950 on miscellaneous, totaling $24,510
  Fact 0.25: Dual-parent families with before-tax income over $102,870 have totals across all age groups of $127,800 housing, $47,640 food, $49,500 transport, $19,080 clothing, $21,810 health, $88,440 child care and education, $35,400 miscellaneous, and $389,670 overall

Retrieved items:
<item 1>
Cost of raising a child
970 1,350 580 710 1,910 630 9,520 12 to 14 2,990 2,130 1,480 690 1,090 1,110 700 9,960 15 to 17 2,990 2,120 1,630 730 1,010 1,290 580 9,970 Total 53,820 31,050
24,630 11,130 14,070 23,640 10,740 169,080 Before - tax income : $59,410 to $102,870 ( Average = $79,940 ) 0 to 2 3,920 1,405 1,690 760 850 2,860 890 12,370 3
to 5 3,920 1,490 1,740 610 800 2,740 1,090 12,390 6 to 8 3,920 2,100 1,860 680 940 1,680 1,110 12,290 9 to 11 3,920 2,
</item 1>

<item 2>
Minimum wage in the United States
March 2013 '' ( PDF ) . Cepr.net . Retrieved 18 October 2017 . Jump up ^ Wolcott , Ben . `` 2014 Job Creation Faster in States that Raised the Minimum Wage '' .
Cepr.net . Retrieved 18 October 2017 . Jump up ^ Stilwell , Victoria ( March 8 , 2014 ) . `` Highest Minimum - Wage State Washington Beats U.S. in Job Creation
'' . Bloomberg . Jump up ^ Sabia , Burkhauser , Hansen ( 2012 ) . Are the Effects of Minimum Wage Increases Always Small ? New Evidence From a Case Study of New
York State . Industrial and Labor Relations Review . Jump up ^ Sabia , J.J. ( 2008 ) . Minimum Wages and the Economic Well ‐ Being of Single Mothers . Journal
of Policy Analysis and Management . Jump up ^ Burkhauser , Couch , Wittenburg ( 2000 ) . Who Minimum Wage Increases Bite : An Analysis Using Monthly Data from
the SIPP and the CPS .
</item 2>

<item 3>
Cost of raising a child
440 15 to 17 2,840 2,270 1,130 460 930 880 670 9,180 Total 51,120 33,090 17,850 7,080 12,840 22,980 12,450 157,410 Before - tax income : $59,410 or more (
Average = $107,820 ) 0 to 2 5,880 2,080 1,920 590 980 3,670 1,650 16,770 3 to 5 5,880 2,070 2,160 500 1,090 4,210 1,750 17,660 6 to 8 5,880 2,680 2,260 530
1,180 3,350 1,930 17,810 9 to 11 5,880 3,000 2,300 610 1,110 3,880 1,880 18,660 12 to 14 5,880 3,080 2,370 650 1,560 4,
</item 3>

<item 4>
Minimum wage in the United States
Since 1984 , the purchasing power of the federal minimum wage has decreased . Measured in real terms ( adjusted for inflation ) using 1984 dollars , the real
minimum wage was $3.35 in 1984 , $2.33 in 1994 , $1.84 in 2004 , and $1.46 in 2014 . If the minimum wage had been raised to $10.10 in 2014 , that would have
equated to $4.40 in 1984 dollars . This would have been equal to a 31 % increase in purchasing power , despite the nominal value of the minimum wage increasing
by 216 % in the same time period . Economic effects ( edit ) The economic effects of raising the minimum wage are controversial . Adjusting the minimum wage may
affect current and future levels of employment , prices of goods and services , economic growth , income inequality , and poverty . The interconnection of price
levels , central bank policy , wage agreements , and total aggregate demand creates a situation in which conclusions drawn from macroeconomic analysis are
highly influenced by the underlying assumptions of the interpreter .
</item 4>

<item 5>
Minimum wage in the United States
Economist Paul Krugman advocated raising the minimum wage moderately in 2013 , citing several reasons , including : The minimum wage was below its 1960s
purchasing power , despite a near doubling of productivity ; The great preponderance of the evidence indicates there is no negative impact on employment from
moderate increases ; and A high level of public support , specifically Democrats and Republican women . Major Political parties ( edit ) Democratic candidates ,
elected officials , and activists support an increase in the minimum wage . In his 2013 State of the Union Address , President Barack Obama called for an
increase in the federal minimum wage to $9 an hour ; several months later , Democrats Tom Harkin and George Miller proposed legislation to increase the federal
minimum wage to $10.10 ; and in 2015 , congressional Democrats introduced a proposal to increase the federal minimum wage to $12 an hour . These efforts did not
succeed , but increases in city and state minimum wages prompted congressional Democrats to continue fighting for an increase on the federal level .
</item 5>

<item 6>
Cost of raising a child
880 3,080 2,370 650 1,560 4,150 1,980 19,670 15 to 17 5,880 3,220 2,370 730 1,550 5,010 1,810 20,570 Total 105,840 48,390 40,140 10,830 22,410 72,810 33,000
333,420 All numbers are in US dollars . India ( edit ) Based on an estimate by Economic Times in April 2011 , the cost of raising a child from birth to age of
majority ( 21 Years ) for a middle to upper - middle income family comes to about ₹ 55 lakh ( US $87,000 ) in total . Cost break up is as follows : Cost of
raising a child in India ( as of April , 2011 ) Expenditure Class Estimated Cost ( Rs .
</item 6>

<item 7>
Minimum wage in the United States
Thus , employers may accept lower profits , raise their prices , or both . If prices increase , consumers may demand a lesser quantity of the product ,
substitute other products , or switch to imported products , due to the effects of price elasticity of demand . Marginal producers ( those who are barely
profitable enough to survive ) may be forced out of business if they can not raise their prices sufficiently to offset the higher cost of labor . Federal
Reserve Bank of Chicago research from 2007 has shown that restaurant prices rise in response to minimum wage increases . However , there are studies that show
that higher prices for products due to increased labor cost are usually only by about 0.4 % of the original price . Effects on crime ( edit ) A 2016 White House
report based on `` back of envelope calculations and literature review '' argued that higher hourly wages led to less crime . The study by the Council of
Economic Advisers calculated that `` raising the minimum wage reduces crime by 3 to 5 percent . '' To get those numbers , the study assumed that `` such a
minimum wage increase would have no employment impacts , with an employment elasticity of 0.1 the benefits would be somewhat lower . ''
</item 7>

<item 8>
Cost of raising a child
Single - Parent Family - USDA Average Spending per Child ( not the basic cost of raising ) ( edit ) Single - Parent Family - USDA Average Spending per Child (
not the basic cost of raising ) Age of Child Housing Food Transport . Clothing Health Child care / Education Misc . Total Before - tax income : Less than
$40,410 ( Average = $18,350 ) 0 to 2 2,840 1,400 680 410 520 1,400 510 7,760 3 to 5 2,840 1,370 920 330 600 1,940 610 8,610 6 to 8 2,840 1,830 1,030 340 670
1,940 780 8,450 9 to 11 2,840 2,010 1,060 400 620 1,360 740 9,030 12 to 14 2,840 2,150 1,130 420 940 1,120 840 9,440 15 to 17 2,840 2,270 1,
</item 8>

<item 9>
Cost of raising a child
Berry Brazelton Tanya Byron Bryan Caplan Rudolf Dreikurs David Elkind Jo Frost Haim Ginott Thomas Gordon Alan E. Kazdin Truby King Annette Lareau Penelope Leach
Madeline Levine William Sears B.F. Skinner Benjamin Spock Baby and Child Care Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Cost_of_raising_a_child&oldid=788344537 '' Categories : Parenting Family Marriage Demographic economics Talk Contents
About Wikipedia Add links This page was last edited on 30 June 2017 , at 22 : 40 . About Wikipedia
</item 9>

<item 10>
Minimum wage in the United States
Former President Bill Clinton advocated raising the minimum wage in 2014 : `` I think we ought to raise the minimum wage because it does n't just raise wages
for the three or four million people who are directly affected by it , it bumps the wage structure everywhere ... The estimates are that 35 million Americans
would get a pay raise if the federal minimum wage was raised ... If you ( raise the minimum wage ) in a phased way , it always creates jobs . Why ? Because
people who make the minimum wage or near it are struggling to get by , they spend every penny they make , they turn it over in the economy , they create jobs ,
they create opportunity , and they take better care of their children . It 's just the right thing to do , but it 's also very good economics . '' Polls ( edit
) The Pew Center reported in January 2014 that 73 % of Americans supported raising the minimum wage from $7.25 to $10 . By party , 53 % of Republicans and 90 %
of Democrats favored this action .
</item 10>

<item 11>
Cost of raising a child
This statistic includes children . Based on UNICEF statistics , in developing countries the cost is roughly US $ 900 for raising a child for a year , and US
$16,200 for raising a child from birth to age 17 . ( This calculation is difficult , since families in developing countries often do not operate with currency ,
but barter or trade to provide for their children . ) Half of all children in the world live in poverty . United Kingdom ( edit ) The annual LV = ( Liverpool
Victoria ) Cost of a Child report calculates the cost of raising a child from birth to 21 years old . The latest report puts the cost as £ 231,843 . The Cost of
a child calculations , from birth to 21 years , were compiled by the Centre of Economic and Business Research ( CEBR ) for LV = in December 2015 and are based
on the cost for the 21 - year period to December 2015 . Additional research was conducted by Opinium Research LLP from 22 to 27 January 2016 . The total sample
size was 1,000 UK adults with children under the age of 18 and was conducted online .
</item 11>

<item 12>
Cost of raising a child
retrieved September 11 , 2013 ( hide ) Parenting Types Adoptive Alloparenting Complex family Coparenting Foster care Kommune 1 Noncustodial Nuclear family
Orphaned Shared Single parent Blended family Surrogacy In loco parentis Theories Areas Attachment theory Applied behavior analysis Behaviorism Child development
Cognitive development Developmental psychology Human development Love Maternal bond Nature versus nurture Parental investment Paternal bond Pediatrics Social
psychology Styles Attachment parenting Concerted cultivation Gatekeeper parent Helicopter parent Nurturant parenting Slow parenting Soccer mom Strict father
model Taking Children Seriously Work at home parent Techniques After - school activity Allowance Bedtime Child care Co-sleeping Homeschooling Latchkey kid
Parent Management Training Play ( date ) Role model Spoiled child Television Toy ( educational ) Discipline Blanket training Corporal punishment in the home
Curfew Grounding Tactical ignoring Time - out Abuse Child abandonment Child abuse Child labour Child neglect Cinderella effect Incest Narcissistic parent
Parental abuse by children Parental alienation Legal and social aspects Child support Cost of raising a child Marriage Parental responsibility Deadbeat parent
Paternity Disownment Experts T.
</item 12>

<item 13>
Cost of raising a child
110 12,290 9 to 11 3,920 2,400 1,870 710 1,000 2,110 1,100 13,110 12 to 14 3,920 2,580 1,990 840 1,410 1,910 1,170 13,820 15 to 17 3,920 2,570 2,150 900 1,330
2,400 1,050 14,320 Total 70,560 37,620 33,900 13,500 18,990 41,100 19,230 234,900 Before - tax income : More than $102,870 ( Average = $180,040 ) 0 to 2 7,100
1,900 2,550 1,050 980 5,090 1,790 20,460 3 to 5 7,100 2,000 2,610 880 930 4,970 1,990 20,480 6 to 8 7,100 2,630 2,
</item 13>

<item 14>
Cost of raising a child
- from Reuters , retrieved August 5 , 2012 . `` Cost of raising children not as high as government would have you believe '' - from caller.com , retrieved March
31 , 2013 . `` Cost of Raising Children in the US '' - from Globe Life Insurance , retrieved September 11 ,
</item 14>

<item 15>
Cost of raising a child
Lakh ) % of Cost Education 25.19 46 % Housing 10.40 19 % Entertainment 6.57 12 % Clothing 3.29 6 % Food 2.74 5 % Transportation 2.74 5 % Healthcare 2.19 4 %
Others 1.64 3 % Total 54.75 100 % Note : Estimate assumes cost of birth , but does n't consider any major illness in child . See also ( edit ) Only child Child
care Child support Childfree Cost of living Demographic economics Family economics Family planning Family values Single parent Middle class squeeze References (
edit ) Jump up ^ Shah , Anup ( September 20 , 2010 ) . `` Poverty Facts and Stats '' . Global Issues . Retrieved August 5 , 2012 . ^ Jump up to : State of the
World 's Children , 2005 , UNICEF Jump up ^ Martin Ravallion , Shaohua Chen and Prem Sangraula , Dollar a day revisited , World Bank , May 2008 Jump up ^ ``
Cost of a child LV = '' . www.lv.com .
</item 15>

<item 16>
Cost of raising a child
480 6 to 8 7,100 2,630 2,730 970 1,080 3,910 2,000 20,420 9 to 11 7,100 2,980 2,730 1,010 1,150 4,350 2,000 21,320 12 to 14 7,100 3,190 2,860 1,170 1,610 4,700
2,070 22,700 15 to 17 7,100 3,180 3,020 1,280 1,520 6,460 1,950 24,510 Total 127,800 47,640 49,500 19,080 21,810 88,440 35,400 389,670 All numbers are in US
dollars . Also notice that the dual parent and solo parent charts use different income ranges so that direct comparison between the two should be undertaken
with care .
</item 16>

<item 17>
Cost of raising a child
Results have been weighted to nationally representative criteria United States ( edit ) The tax exemption per child is $3,900 in 2013 which is based on the
basic cost of raising a child . Plus there is a tax credit up to $1000 for each child. citation needed Based on a survey by the U.S. Department of Agriculture ,
the table below shows the estimated Average Spending on Children by Families . The data comes from the Consumer Expenditure Survey by the U.S. Department of
Labor , conducted from 2005 - 06 . The figures have been updated to 2011 dollars using the Consumer Price Index . However , some dispute the numbers as being
biased high for political reasons ( e.g. , Texas A&M University Finance Professor H. Swint Friday : `` The numbers , reported by the U.S. Department of
Agriculture , are outrageously misleading . Often government statistics are produced for political objectives that cause the research methodology to be biased
toward finding the highest dollar amount to support the objective . '' ) . These figures from the USDA go up to age 18 , and do not include any college or
university education .
</item 17>

<item 18>
Cost of raising a child
Nor does it offer any spending estimates if the child remains in the home as a dependent after the age of 18 . Both tables are for the United States overall ,
not based on any specific region in the country . Dual - parent family - USDA Average spending per child ( not the basic cost of raising ) ( edit ) Dual -
Parent Family - USDA Average Spending per Child ( not the basic cost of raising ) Age of Child Housing Food Transport . Clothing Health Child Care / Education
Misc . Total Before - tax income : Less than $59,410 ( Average = $38,000 ) 0 to 2 2,990 1,160 1,170 640 630 2,040 420 9,050 3 to 5 2,990 1,260 1,230 500 590
1,910 620 9,100 6 to 8 2,990 1,710 1,350 570 660 1,290 630 8,760 9 to 11 2,990 1,970 1,350 580 710 1,910 630 9,
</item 18>

<item 19>
Cost of raising a child
Cost of raising a child - wikipedia Cost of raising a child Jump to : navigation , search The cost of raising a child varies from country to country . The cost
of raising a child is usually determined according to a formula that accounts for major areas of expenditure , such as food , housing , and clothing . However ,
any given family 's actual expenses may differ from the estimates . For example , the rent on a home does not usually change when the tenants have another child
, so the family 's housing costs may remain the same . In other cases , the home may be too small , in which case the family might move to a larger home at a
higher cost . Contents ( hide ) 1 Developing countries 2 United Kingdom 3 United States 3.1 Dual - Parent Family - USDA Average Spending per Child ( not the
basic cost of raising ) 3.2 Single - Parent Family - USDA Average Spending per Child ( not the basic cost of raising ) 4 India 5 See also 6 References 7
External links Developing countries ( edit ) According to Globalissues.org , `` Almost half the world -- over three billion people -- live on less than $2.50 a
day . ''
</item 19>

<item 20>
Cost of raising a child
www.lv.com . Retrieved 2016 - 06 - 27 . Jump up ^ Friday , H. Swint ( July 20 , 2007 ) . `` Cost of raising children not as high as government would have you
believe '' . caller.com . Retrieved March 31 , 2013 . Jump up ^ http://abcnews.go.com/Business/page?id=4019746 ^ Jump up to : Lino , Mark . `` Expenditures on
Children by Families , 2011 ( Miscellaneous Publication Number 1528 - 2011 ) '' ( PDF ) . United States Department of Agriculture , Center for Nutrition Policy
and Promotion . Retrieved August 5 , 2012 . Jump up ^ `` How much it cost to raise a child '' ( pdf ) . report . Economic Times . 18 April 2011 . Retrieved 13
July 2016 . External links ( edit ) `` Raising that ' 07 baby will cost $204,060 in U.S. '' - from Reuters , retrieved August 5 , 2012 .
</item 20>
=== END ITEM id=285f6d1e02e447a6 ===

=== ITEM id=daf0597504e2a60d ===
Gold sentences and facts:
Sentence 0:  His experimental works are well known and appropriately discussed in Malayalam Cinema industry and his debut movie Jalachhayam (2010) was well discussed according to its experimental approach.
  Fact 0.0: His experimental works are well known in the Malayalam Cinema industry.
  Fact 0.1: His experimental works are appropriately discussed in the Malayalam Cinema industry.
  Fact 0.2: His debut movie is Jalachhayam.
  Fact 0.3: Jalachhayam was released in 2010.
  Fact 0.4: Jalachhayam was well discussed according to its experimental approach.
Sentence 1: Jacques Feyder (] ; 21 July 1885 – 24 May 1948) was a Belgian actor, screenwriter and film director who worked principally in France, but also in the USA, Britain and Germany.
  Fact 1.0: Jacques Feyder was born on 21 July 1885.
  Fact 1.1: Jacques Feyder died on 24 May 1948.
  Fact 1.2: Jacques Feyder was a Belgian actor.
  Fact 1.3: Jacques Feyder was a Belgian screenwriter.
  Fact 1.4: Jacques Feyder was a Belgian film director.
  Fact 1.5: Jacques Feyder worked principally in France.
  Fact 1.6: Jacques Feyder also worked in the USA.
  Fact 1.7: Jacques Feyder also worked in Britain.
  Fact 1.8: Jacques Feyder also worked in Germany.

Retrieved items:
<item 1>
Felix the Cat
Felix the Cat is a funny-animal cartoon character created in the silent film era.

 The anthropomorphic black cat with his black body, white eyes, and giant grin, coupled with the surrealism of the situations in which his cartoons place him,
combine to make Felix one of the most recognized cartoon characters in film history.

 Felix was the first character from animation to attain a level of popularity sufficient to draw movie audiences.
</item 1>

<item 2>
Jalachhayam
Jalachhayam (മലയാളം: ) is a 2010 Indian Malayalam-language Experimental film, produced and directed by Sathish Kalathil under the banner of 'The People's
Films'.

 The story was written by Sujith Aalungal and describes the warm relationship between a village man and an artist (painter) from the city.
</item 2>

<item 3>
AES+F
AES+F is an artist collective of four Russian artists: Tatiana Arzamasova (1955), Lev Evzovich (1958), Evgeny Svyatsky (1957), and Vladimir Fridkes (1956).

 It was first formed as AES Group in 1987 by Arzamasova, Evzovich, and Svyatsky, becoming AES+F when Fridkes joined in 1995.

 The collective works in photography, video, installation, and animation, as well as more traditional media, such as painting, drawing, and sculpture.

 AES+F's early work included performance, installation, painting, and illustration.

 Well known for their monumental video-art installations that Gareth Harris describes as "monumental painting set in motion", AES+F create grand visual
narratives that explore contemporary global values, vices and conflicts.
</item 3>

<item 4>
Pension Mimosas
Pension Mimosas is a 1935 French film directed by Jacques Feyder.

 Based on an original scenario by Feyder and Charles Spaak, it is a psychological drama set largely in a small hotel on the Côte d'Azur, and it provided
Françoise Rosay with one of the most substantial acting roles of her career.
</item 4>

<item 5>
Shafiq Syed
Shafiq Syed (born 1976) is a former Indian child actor turned auto rickshaw driver.

 At the age of twelve, he starred in a lead role in the Mira Nair's Academy Award-nominated film "Salaam Bombay!

" (1988), for which he also received the 1989 National Film Award for Best Child Artist at the 36th National Film Awards.

 He drives an auto rickshaw in Bangalore and also works as an assistant in television production units.
</item 5>

<item 6>
Alain Jessua
Alain Jessua (born 16 January 1932) is a French film director and screenwriter.

 He directed ten films between 1956 and 1997.

 He worked as assistant director for Jacques Becker on the set of "Casque d'or", with Max Ophüls for "Madame de..." and "Lola Montès" and with Marcel Carné on
"Wasteland". "

Léon la lune" his first short film won the influential Prix Jean Vigo in 1957.

 He directed first feature film in 1963 "La vie à l'envers" that won Best First Film at Venice Film Festival, in 1964.
</item 6>

<item 7>
Patrick Baudry
Patrick Pierre Roger Baudry (born March 6, 1946 in Cameroon), is a retired Lieutenant Colonel in the French Air Force and a former CNES astronaut.

 In 1985, he became the second French citizen in space, after Jean-Loup Chrétien, when he flew aboard NASA's Space Shuttle mission STS-51-G.
</item 7>

<item 8>
Jacques Feyder
Jacques Feyder (] ; 21 July 1885 – 24 May 1948) was a Belgian actor, screenwriter and film director who worked principally in France, but also in the USA,
Britain and Germany.

 He was a leading director of silent films during the 1920s, and in the 1930s he became associated with the style of poetic realism in French cinema.

 He adopted French nationality in 1928.
</item 8>

<item 9>
Jacques Natanson
French writer Jacques Natanson (15 May 1901 – 19 May 1975) first became involved in the movies in 1929 when one of his plays was adapted for the screen.

 He enjoyed a fruitful collaboration with Max Ophüls, on such films as "La Ronde" (1951, earning an Academy Award nomination), "Le Plaisir" (1952) and "Lola
Montès" (1955).
</item 9>

<item 10>
L'Atlantide (1921 film)
L'Atlantide is a 1921 French-Belgian silent film directed by Jacques Feyder, and the first of several adaptations of the best-selling novel "L'Atlantide" by
Pierre Benoit.
</item 10>

<item 11>
Michel Foucault
Paul-Michel Foucault (15 October 1926 – 25 June 1984), generally known as Michel Foucault (] ), was a French philosopher, historian of ideas, social theorist,
and literary critic.
</item 11>

<item 12>
Sathish Kalathil
Sathish Kalathil (മലയാളം: ) is an Indian film and documentary Director and Producer in malayalam.

 He is also Story Writer, and Lyricist.

 His experimental works are well known and appropriately discussed in Malayalam Cinema industry and his debut movie Jalachhayam (2010) was well discussed
according to its experimental approach.

 Actually, his first venture was in 2008 named Veena Vaadanam, a documentary film about Art (Painting) and that was his first experimental entry in movie.

 In 2012, he directed Laloorinu Parayanullathu, a social committed documentary film about Municipal solid waste.
</item 12>

<item 13>
Kevin Mayer
Kevin Mayer (] , ] or ] , born 10 February 1992) is a French athlete specializing in combined events.

 A native of Drôme in southeast France, Mayer excelled in combined events from a young age; highlights from his youth career include winning gold medals in the
octathlon at the 2009 World Youth Championships and in the decathlon at the 2010 World Junior Championships and at the 2011 European Athletics Junior
Championships, establishing a new national junior record at the latter.
</item 13>

<item 14>
Émile Verdet
Marcel Émile Verdet (13 March 1824 – 3 June 1866) was a French physicist.

 He worked in magnetism and optics, editing the works of Augustin-Jean Fresnel.

 Verdet did much to champion the early theory of the conservation of energy in France through his editorial supervision of the "Annales de chimie et de
physique".
</item 14>

<item 15>
Jean-Loup Chrétien
Jean-Loup Jacques Marie Chrétien (born 20 August 1938) is a French retired "Général de Brigade" (brigadier general) in the "Armée de l'Air" (French air force),
and a former CNES spationaut.

 He flew on two Franco-Soviet space missions and a NASA Space Shuttle mission.

 Chrétien was the first Frenchman and the first western European in space.
</item 15>

<item 16>
Bertalan Farkas
Bertalan Farkas (born August 2, 1949) is the first Hungarian cosmonaut and the first Esperantist in space.

 He is currently the president of Airlines Service and Trade.

 With Charles Simonyi's travel, Farkas is no longer the only Hungarian who has been to space (he is still the only astronaut, as Simonyi flew as a space
tourist).
</item 16>

<item 17>
Fayard Nicholas
Fayard Antonio Nicholas (October 20, 1914 – January 24, 2006) was an American choreographer, dancer and actor.

 He and his younger brother Harold Nicholas made up the Nicholas Brothers tap-dance duo, who starred in the MGM musicals "An All-Colored Vaudeville Show"
(1935), "Stormy Weather" (1943), "The Pirate" (1948), and "Hard Four" (2007).

 The Nicholas brothers also starred in the 20th Century-Fox musicals "Down Argentine Way" (1940), "Sun Valley Serenade" (1941), and "Orchestra Wives" (1942).
</item 17>

<item 18>
Anatoly Maltsev
Anatoly Ivanovich Maltsev (also: Malcev, Mal'cev; Russian: Анато́лий Ива́нович Ма́льцев; 27 November N.S./14 November O.S. 1909, Moscow Governorate – 7 June
1967, Novosibirsk) was born in Misheronsky, near Moscow, and died in Novosibirsk, USSR.

 He was a mathematician noted for his work on the decidability of various algebraic groups. Malcev algebras (generalisations of Lie algebras) are named after
him.
</item 18>

<item 19>
Christer Fuglesang
Arne Christer Fuglesang (] ) (born March 18, 1957 in Stockholm) is a Swedish physicist and an ESA astronaut.

 He was first launched aboard the STS-116 Space Shuttle mission on December 10, 2006, at 01:47 GMT, making him the first Swedish citizen in space.
</item 19>

<item 20>
François Englert
François Baron Englert (] ; born 6 November 1932) is a Belgian theoretical physicist and 2013 Nobel prize laureate (shared with Peter Higgs).

 He is Professor emeritus at the Université libre de Bruxelles (ULB) where he is member of the Service de Physique Théorique.

 He is also a Sackler Professor by Special Appointment in the School of Physics and Astronomy at Tel Aviv University and a member of the Institute for Quantum
Studies at Chapman University in California.

 He was awarded the 2010 J. J. Sakurai Prize for Theoretical Particle Physics (with Gerry Guralnik, C. R. Hagen, Tom Kibble, Peter Higgs, and Robert Brout), the
Wolf Prize in Physics in 2004 (with Brout and Higgs) and the High Energy and Particle Prize of the European Physical Society (with Brout and Higgs) in 1997 for
the mechanism which unifies short and long range interactions by generating massive gauge vector bosons.

 He has made contributions in statistical physics, quantum field theory, cosmology, string theory and supergravity.
</item 20>
=== END ITEM id=daf0597504e2a60d ===
