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

=== ITEM id=020ed47f8b84f22d ===
Gold sentences and facts:
Sentence 0: Jürgen Melzer (born 22 May 1981 in Vienna) is an Austrian tennis player.
  Fact 0.0: Jürgen Melzer was born on 22 May 1981.
  Fact 0.1: Jürgen Melzer was born in Vienna.
  Fact 0.2: Jürgen Melzer is an Austrian tennis player.
Sentence 1: Tom Gullikson (born September 8, 1951) is a tennis coach and former professional tennis player from the United States.
  Fact 1.0: Tom Gullikson was born on September 8, 1951.
  Fact 1.1: Tom Gullikson is a tennis coach.
  Fact 1.2: Tom Gullikson is a former professional tennis player.
  Fact 1.3: Tom Gullikson is from the United States.

Retrieved items:
<item 1>
Ernests Gulbis
Ernests Gulbis (] , born 30 August 1988, and nicknamed "The Gull" or "Ernie") is a Latvian professional tennis player.

 In 2008, Gulbis won his first ATP Tour doubles title at the U.S. Men's Clay Court Championships, teaming with Rainer Schüttler, and in 2010 won his first ATP
Tour singles title in the Delray Beach, defeating Ivo Karlović in the final.

 In total, Gulbis has 6 ATP titles to his name and has never lost a final.

 His best performance at a Grand Slam is reaching the semifinals of the 2014 French Open.

 He had previously reached the quarterfinals of the 2008 French Open.

 Gulbis' career-high singles ranking is world No. 10, making him the only Latvian tennis player ever to be ranked inside the top 10 in ATP Singles Ranking.

 He achieved this in June 2014.
</item 1>

<item 2>
Tom Gullikson
Tom Gullikson (born September 8, 1951) is a tennis coach and former professional tennis player from the United States.
</item 2>

<item 3>
Vitas Gerulaitis
Vytautas Kevin Gerulaitis (July 26, 1954 – September 17, 1994) was an American professional tennis player.

 In 1975, Gerulaitis won the men's doubles title at Wimbledon, partnering with Sandy Mayer.

 He won the men's singles title at one of the two Australian Open tournaments held in 1977 (Gerulaitis won the tournament that was held in December, while
Roscoe Tanner won the earlier January tournament).

 Gerulaitis also won two Italian Open titles, in 1977 and 1979, and the WCT Finals in Dallas, in 1978.
</item 3>

<item 4>
Julian Knowle
Julian Knowle (born 29 April 1974) is an Austrian male professional tennis player.

 Being a born left-hander, Knowle is now one of the few on the ATP Tour who plays his forehand, backhand, and even volleys double-handed.

 He was Austria's most successful doubles player in history by reaching world no. 6 in the ATP doubles rankings in January 2008, before being matched by Jürgen
Melzer, who reached no. 6 in September 2010, and overtaken by Alexander Peya, who reached no. 3 in August 2013.
</item 4>

<item 5>
Thomaz Koch
Thomaz Koch (born May 11, 1945 in Porto Alegre), is a left-handed former tennis player from Brazil, who was a quarter-finalist at the French Open, Wimbledon and
the U.S. National Championships.
</item 5>

<item 6>
1983 Bristol Open – Doubles
Tim Gullikson and Tom Gullikson were the defending champions, but Tim Gullikson did not participate this year.

 Tom Gullikson partnered Johan Kriek, losing in the final.
</item 6>

<item 7>
Jorge Lozano
Jorge Lozano (born 17 May 1963 in San Luis Potosí) is a retired professional tennis player from Mexico.

 He reached his highest doubles ranking of World No. 4 in August 1988.

 His highest singles ranking was World No. 51, achieved the following month.

 During his career, he won two mixed doubles titles at the French Open: in 1990 with Arantxa Sánchez, and in 1988 with Lori McNeil.

 He reached the round of 16 in singles at the 1988 US Open and also the semifinal in doubles that same year.

 Qualified twice for the Doubles Masters at the Royal Albert Hall in London and reached the semifinals in 1988.

 In his career, he won nine doubles titles, but no singles titles.

 He turned professional in 1986, and in his career, he won $U.S.739,424 in prize money.

 He was the first player to be beaten by Pete Sampras in the main draw of a Grand Slam tournament, at the French Open in 1989.
</item 7>

<item 8>
Marc Rosset
Marc Rosset (born 7 November 1970) is a former professional tennis player from Switzerland who is best remembered for winning the men's singles gold medal at
the 1992 Olympic Games.

 He also won one Grand Slam doubles title at the French Open in 1992 partnering compatriot Jakob Hlasek.
</item 8>

<item 9>
2005 BNP Paribas Masters – Doubles
Jonas Björkman and Todd Woodbridge were the defending champions, but did not participate together this year.

 Björkman partnered Max Mirnyi, losing in the first round.

 Woodbridge retired from professional tennis earlier in the year.
</item 9>

<item 10>
Graph query row:
person: Jürgen Melzer
nationality: Austrian
professional_status: tennis player
</item 10>

<item 11>
1999 Egger Tennis Festival – Doubles
The 1999 Egger Tennis Festival – Singles was the singles event of the twenty-ninth edition of the Egger Tennis Festival; a WTA Tier IV tournament and the second
most prestigious women's tennis tournament held in Austria.

 Laura Montalvo and Paola Suárez were the defending champions, but they didn't compete together this year.

 Montalvo played with Olga Lugina as the third seed, while Suárez teamed up with Virginia Ruano Pascual as the second seed.
</item 11>

<item 12>
Gerald Melzer
Gerald Melzer (born 13 July 1990) is a professional Austrian tennis player.

 As a qualifier, he reached the semifinals of Münich in 2015.

 He achieved a career-high singles ranking of world No. 68 in November 2016.
</item 12>

<item 13>
Jürgen Melzer
Jürgen Melzer (born 22 May 1981 in Vienna) is an Austrian tennis player.

 He reached a career-high singles ranking of world No. 8 in April 2011, and a doubles ranking of world No. 6 in September 2010.

 He is a left-handed tennis player, but is right-handed in everyday life.

 He has a younger brother, Gerald Melzer, with whom he has played doubles in several tournaments.
</item 13>

<item 14>
Iveta Benešová
Iveta Benešová (] ) (formerly Melzer, Czech: Melzerová ; born 1 February 1983) is a Czech former professional tennis player.

 She began playing tennis at age of 7 and turned professional in 1998 in Prague.

 She has won two WTA Tour events and one Grand Slam in mixed doubles partnering with Jürgen Melzer at the 2011 Wimbledon Championships.

 On 14 September 2012 she married Jürgen Melzer and adopted his family name.

 She announced her retirement from professional tennis via her Facebook page 13/08/2014.

 In 2015, she divorced Melzer and reverted to using her maiden name.
</item 14>

<item 15>
2006 Generali Ladies Linz – Doubles
Gisela Dulko and Květa Peschke were the defending champions, but competed this year with different partners.

 Dulko teamed up with Michaëlla Krajicek and lost in first round to Eleni Daniilidou and Jasmin Wöhr, while Peschke teamed up with Francesca Schiavone and had
to withdrew in their semifinal match (against Corina Morariu and Katarina Srebotnik) as Schiavone had her right knee injured.
</item 15>

<item 16>
Carly Gullickson
Carly Gullickson (born November 26, 1986) is a former American professional tennis player.
</item 16>

<item 17>
2012 US Open – Men's Doubles
Jürgen Melzer and Philipp Petzschner were the defending champions, but lost in the second round to Jamie Delgado and Ken Skupski.

 Melzer and Petzschner needed a wildcard to compete because they forgot to sign up.

<br>
</item 17>

<item 18>
2010 Pilot Pen Tennis – Men's Doubles
Julian Knowle and Jürgen Melzer were the defending champions, but Melzer chose not to participate this year.As a result, Knowle partnered with Andy Ram, but
they lost to Robert Lindstedt and Horia Tecău in the semifinals.

 Lindstedt and Tecău went on to win the tournament, after defeating Rohan Bopanna and Aisam-ul-Haq Qureshi in the final 6–4, 7–5.
</item 18>

<item 19>
Graph query row:
person: Tom Gullikson
nationality: None
professional_status: ['tennis coach', 'former professional tennis player']
</item 19>

<item 20>
Martin Legner
Martin Legner (born December 17, 1961 in Tyrol) is a professional Austrian wheelchair tennis player who has been ranked number one for wheelchair doubles.

 Legner has won the Australian Open doubles title four times with Robin Ammerlaan since 2000, and has won eight doubles titles.

 Six of them are Australian Open Titles, the other two being French Open titles.

 He has won one French Open and one Australian Open singles title.

 He has represented his country at every Summer Paralympics since 1992, and has competed in both singles and doubles at all of those Games.

 His favorite surfaces are clay and hard court.

 As of April 7, 2007 his highest singles rank was number three.

 Also of that date, he was ranked number six for singles and doubles.

 His wheelchair is manufactured by Kronbickler.

 Legner is a fan of Bob Marley, and listens to his music aside from tennis.
</item 20>
=== END ITEM id=020ed47f8b84f22d ===

=== ITEM id=e79b213a885f9a27 ===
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
System PlayChoice - 10 Super Famicom Box Nintendo Super System Peripherals Add - ons 3D System Data Recorder Disk System Satellaview Super NES CD - ROM (
unreleased ) Super Game Boy Game Boy Camera Game Boy Printer 64DD Rumble Pak e-Reader Game Boy Player Connectivity NES Four Score NES Satellite Game Link Cable
GCN - GBA Link Cable Controllers Family BASIC NES Advantage NES Zapper Power Pad R.O.B. Speedboard SNES Mouse Super Scope Nintendo 64 controller GameCube
controller WaveBird Wireless Wii Balance Board Wii Remote Classic Controller MotionPlus Wii Zapper Third - party accessories Wii Speak Wii U GamePad Wii U Pro
Controller Joy - Con Networking Family Computer Network System Teleplay Modem XBAND Satellaview Nintendo Wi - Fi USB Connector Other Nintendo Power Nintendo DS
& DSi Browser Amiibo Technology Media NES Game Pak SNES Game Pak N64 Game Pak Game Boy Advance Video Nintendo optical discs Nintendo game card Processors 2A03
PPU 5A22 S - APU GSU RCP Gekko Broadway Hollywood PICA200 Espresso Erista List of products Nintendo franchises Mario Super Mario Mario Kart Mario Party Dr.
</item 1>

<item 2>
History of Nintendo
Camelot Software Planning DeNA Game Freak Genius Sonority Good - Feel Grezzo HAL Laboratory Intelligent Systems Next Level Games The Pokémon Company Former
divisions Research & Development 1 Research & Development 2 Entertainment Analysis & Development ( EAD ) Software Planning & Development ( SPD ) Integrated
Research & Development ( IRD ) System Development ( NSD ) Nintendo video game hardware Consoles Home NES Famicom Titler Twin Famicom NES - 101 Sharp Nintendo
Television NES Classic Edition accessories Super NES New - Style SF Naizou TV SF1 Super NES Classic Edition Nintendo 64 iQue Player GameCube Panasonic Q
accessories Wii Wii U Switch Handheld Game Boy Game Boy Color Virtual Boy Game Boy Advance SP Micro Dockable Entertainment Pokémon Mini Nintendo DS Lite DSi
Nintendo 3DS 2DS New 3DS New 2DS XL Dedicated Home Color TV - Game NES Classic Edition Super NES Classic Edition Handheld Game & Watch Mini Classics Pokémon
Pikachu Arcade VS .
</item 2>

<item 3>
History of Nintendo
It was followed by a licensed television adaption named The Super Mario Bros. Super Show ! , which was released by DIC Entertainment and Viacom Enterprises in
that year to capitalise on the game 's immense popularity . The Super Famicom was released in Japan on November 21 , 1990 . The system 's launch was widely
successful , and the Super Famicom was sold out across Japan within three days , selling 1.6 million units by June 1991 . In August 1991 , the Super Famicom was
launched in the US under the name `` Super Nintendo Entertainment System '' ( SNES ) , followed by Europe in 1992 . The Super Nintendo Entertainment System
followed in the steps of its predecessor , with high technical specifications for its era . The controller of the SNES had also improved over that of the NES ,
as it now had rounded edges and four new buttons , a standard which is evident on many modern controllers today . The original North American SNES , c. 1991
Nintendo had also begun development on a CD - ROM attachment for the SNES / Super Famicom .
</item 3>

<item 4>
History of Nintendo
In 1982 , Nintendo developed a prototype system dubbed the `` Advanced Video System '' ( or AVS for short ) and had controllers much like the NES . There were
accessories such as a tape drive , a joystick and a lightgun , and along with all of that , the system was made of a computer , much like the Atari 400 ,
Commodore Vic - 20 and Commodore 64 . It was never released and is on display at the Nintendo World Store in New York . In July 1983 , Nintendo released the
Famicom ( Family Computer ) system in Japan , which was its first attempt at a cartridge - based video game console . The system sold over 500,000 units within
two months at a price around $100 USD . However , after a few months of favorable sales , Nintendo received complaints that some Famicom consoles would freeze
when the player attempted to play certain games . The fault was found in a malfunctioning chip and Nintendo decided to recall all Famicom units that were
currently on store shelves , which ultimately cost them approximately half a million USD .
</item 4>

<item 5>
History of Nintendo
Mario Mario Artist Mario RPG Mario Sports Mario vs. Donkey Kong Donkey Kong Luigi Yoshi Wario Other 1080 ° Animal Crossing Another Code Art Academy Art Style
Balloon Fight Bit Generations BoxBoy ! Brain Age Chibi - Robo ! Custom Robo Daigasso ! Band Brothers Dillon 's Rolling Western Endless Ocean Excite Famicom
Detective Club F - Zero Fire Emblem Fluidity Game & Watch Golden Sun Kid Icarus Kirby The Legendary Starfy The Legend of Zelda Master of Illusion Metroid Mother
/ EarthBound NES Remix Nintendogs Osu ! Tatakae ! Ouendan Pikmin Pilotwings Pokémon Pushmo Punch - Out ! ! Puzzle League Rhythm Heaven Sheriff Sin and
Punishment Space Fever Splatoon StarTropics Star Fox Steel Diver Style Savvy Super Smash Bros . Tomodachi Touch ! Generations Vegas Wars Wave Race Wii Xenoblade
Chronicles X Yakuman Co-owned Cruis'n ( with Eugene Jarvis ) Fatal Frame / Project Zero ( with Koei Tecmo ) Electronics industry in Japan Companies Current
Alaxala Networks Alinco Alps Alpine Anritsu AOR Audio - Technica Brother Canon Casio
</item 5>

<item 6>
History of Nintendo
ISBN 2 - 918272 - 15 - 9 . External links ( edit ) History of Nintendo article at Gameplayer Nintendo Presidents Fusajiro Yamauchi ( 1889 -- 1929 ) Sekiryo
Kaneda ( 1929 -- 1949 ) Hiroshi Yamauchi ( 1949 -- 2002 ) Satoru Iwata ( 2002 -- 2015 ) Tatsumi Kimishima ( 2015 -- 2018 ) Shuntaro Furukawa ( 2018 -- present )
Locations Nintendo New York Shigureden Products Video games Video games Consoles Controllers Mobile games Toys Love Tester Nintendo tumbler puzzle Ultra Hand
Ultra Machine Services Nintendo eShop Nintendo Network Nintendo Network Service Database Club Nintendo Publications Nintendo Fun Club Nintendo La Rivista
Ufficiale Nintendo Magazine System ( Australia ) Nintendo Player 's Guide Nintendo Power Official Nintendo Magazine Events Camp Hyrule Classic Tetris World
Championship Nintendo Direct presentations Iwata Asks interviews Nintendo Campus Challenge Nintendo Campus Challenge 1991 Nintendo Campus Challenge 1992
Nintendo Fusion Tour Nintendo PowerFest ' 94 Nintendo World Championships Legal cases Atari Games Corp. v. Nintendo of America Inc .
</item 6>

<item 7>
History of Nintendo
v. Nintendo of America Inc . Lewis Galoob Toys , Inc. v. Nintendo of America , Inc . Universal City Studios , Inc. v. Nintendo Co. , Ltd . Related History
Development teams Characters My Nintendo Nintendo Australia Marketing Nintendo Power Line Nintendo Selects Nintendo Space World Symphonic Legends -- Music from
Nintendo Billy Berghammer Fusajiro Yamauchi Nintendo development teams Divisions Entertainment Planning & Development European Research & Development Network
Service Database Platform Technology Development Software Technology Subsidiaries 1 - UP Studio Monolith Soft Nd Cube Retro Studios iQue Affiliated Creatures
Inc .
</item 7>

<item 8>
History of Nintendo
This was the first involvement of Nintendo in video games . According to Martin Picard in the International Journal of Computer Game Research : `` in 1971 ,
Nintendo had -- even before the marketing of the first home console in the United States -- an alliance with the American pioneer Magnavox to develop and
produce optoelectronic guns for the Odyssey ( released in 1972 ) , since it was similar to what Nintendo was able to offer in the Japanese toy market in 1970s
'' . In 1973 , its focus shifted to family entertainment venues with the Laser Clay Shooting System , using the same light gun technology used in Nintendo 's
Kousenjuu series of toys , and set up in abandoned bowling alleys . Following some success , Nintendo developed several more light gun machines for the emerging
arcade scene . While the Laser Clay Shooting System ranges had to be shut down following excessive costs , Nintendo had found a new market . In 1974 , Nintendo
secured the rights to distribute the Magnavox Odyssey video game console in Japan .
</item 8>

<item 9>
History of Nintendo
The New York Times . Retrieved 17 December 2014 . Jump up ^ History of Nintendo - Toys & Arcades ( 1969 - 1982 ) Archived 2010 - 03 - 29 at the Wayback Machine
. ( archived ) , Nintendo Land Jump up ^ Voskuil , Erik ( 20 February 2011 ) . `` Nintendo Light - beam games Kôsenjû SP and Kôsenjû Custom ( 光線 銃 SP , 光線 銃
カスタム 1970 - 1976 ) '' . Before Mario . Retrieved 17 December 2014 . Jump up ^ Voskuil , Erik ( 1 February 2014 ) . `` What does the Nintendo Ele - conga sound
like ? '' . Before Mario . Retrieved 17 December 2014 . Jump up ^ The Ten Greatest Years in Gaming Archived 2008 - 04 - 19 at the Wayback Machine.
</item 9>

<item 10>
History of Nintendo
Nintendo now began to experiment in other areas of business using the newly injected capital . During the period of time between 1963 and 1968 , Nintendo set up
a taxi company , `` love hotel '' chain , food company ( trying to sell instant rice , similar to instant noodles ) and several other things ( including a
vacuum cleaner , Chiritory , which later appeared as a two - player game in WarioWare , Inc. : Mega Microgame $ in 2003 ) . All these ventures eventually failed
, except toymaking , where they had some earlier experience from selling playing cards . In 1964 , while Japan was experiencing an economic boom due to the
Tokyo Olympics , the playing card business reached its saturation point . Japanese households stopped buying playing cards , and the price of Nintendo stock
fell from 900 yen to 60 yen . In 1965 , Nintendo hired Gunpei Yokoi as a maintenance engineer for the assembly line . However , Yokoi soon became famous for
much more than his ability to repair conveyor belts .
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
However , Yokoi soon became famous for much more than his ability to repair conveyor belts . 1966 -- 1972 : toy company and new ventures ( edit ) Nintendo
struggled to survive in the Japanese toy industry ; it was still small at this point , and dominated by already well - established companies such as Bandai and
Tomy . Because of the generally short product life cycle of toys , the company always had to come up with new products . This was the beginning of a major new
era for Nintendo . In 1966 , Yamauchi was observing a hanafuda factory . He noticed an extending arm , which was made by one of their maintenance engineers ,
Gunpei Yokoi , for his own amusement . Yamauchi ordered Yokoi to develop it as a proper product for the Christmas rush . Released as the `` Ultra Hand '' , it
would become one of Nintendo 's earliest toy blockbusters , selling over a million units . Seeing that Yokoi had promise , Yamauchi pulled him off assembly line
work . Yokoi was soon moved from maintenance duty to product development . Due to his electrical engineering background , it soon become apparent that Yokoi was
quite adept at developing electronic toys .
</item 12>

<item 13>
History of Nintendo
The Nintendo Entertainment System ( NES ) , released in 1985 , is one of the most popular consoles of all time . Nintendo was determined not to make the same
mistakes in the US that Atari had . Because of massive influxes of games that were regarded as some of the worst ever created , gaming had almost completely
died out in America . Nintendo decided that to avoid facing the same problems , they would only allow games that received their `` Seal of Quality '' to be sold
for the Famicom . In 1985 , Nintendo announced that they were releasing the Famicom worldwide with a different design under the name the Nintendo Entertainment
System ( NES ) . They used a creative tactic to counter the bad view that the media was giving on video games , and released the NES with R.O.B. units that
connected to the console and were synchronised to the games . To ensure the localization of the highest - quality games by third - party developers , Nintendo
of America limited the number of game titles third - party developers could release in a single year to five .
</item 13>

<item 14>
History of Nintendo
Contents ( hide ) 1 Origin 2 1889 -- 1965 : As a card company 3 1966 -- 1972 : Toy company and new ventures 4 1972 -- present : Electronic games 4.1 Color TV -
Game 6 4.2 Game & Watch and Nintendo Entertainment System 4.3 Game Boy and Super NES 4.4 Nintendo 64 and Game Boy Color 4.5 Game Boy Advance and GameCube 4.6
Nintendo DS and Wii 4.7 Nintendo 3DS , Wii U , and Nintendo Switch 5 References 6 Further reading 7 External links Origin ( edit ) Nintendo poster from late
Meiji Era Nintendo started out as a small Japanese company , founded by Fusajiro Yamauchi on September 23 , 1889 , as Nintendo Koppai . Based in Kyoto , Japan ,
the business produced and marketed Hanafuda cards . The name `` Nintendo '' is commonly assumed to mean `` leave luck to heaven '' , but there are no historical
records to validate this assumption .
</item 14>

<item 15>
History of Nintendo
History of Nintendo - wikipedia History of Nintendo Jump to : navigation , search This article needs additional citations for verification . Please help improve
this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( November 2006 ) ( Learn how and when to remove this
template message ) The history of Nintendo traces back to 1889 , when it was founded to produce handmade hanafuda cards . Nintendo Co. , Ltd. ( 任天堂 株式 会社 ,
Nintendō kabushikigaisha ) is a Japanese multinational consumer electronics company headquartered in Kyoto , Japan . It eventually became one of the most
prominent figures in today 's video game industry , being the world 's largest video game company by revenue .
</item 15>

<item 16>
History of Nintendo
These devices had a much higher novelty value than traditional toys , allowing Nintendo to charge a higher price margin for each product . Yokoi went on to
develop many other toys , including the Ten Billion Barrel puzzle , a baseball throwing machine called the Ultra Machine , and a Love Tester . Another invention
of his , in collaboration with Masayuki Uemura from Sharp , was the Nintendo Beam Gun Game , the precursor to the NES Zapper ( which was used in games like Duck
Hunt . ) . Nintendo released the first solar - powered light gun , the Nintendo Beam Gun , in 1970 ; this was the first commercially available light - gun for
home use , produced in partnership with Sharp . In 1972 , Nintendo released the Ele - Conga , one of the first programmable drum machines . It could play
pre-programmed rhythms from disc - shaped punch cards , which could be altered or programmed by the user , to play different patterns . 1972 -- present :
electronic games ( edit ) In 1972 , the first commercially available video game console , the Magnavox Odyssey , had a light gun accessory , the Shooting
Gallery . This was the first involvement of Nintendo in video games .
</item 16>

<item 17>
History of Nintendo
During this period , Nintendo rekindled their desire to release the Famicom ( Or Nintendo Entertainment System ) in the US . Since the company had very little
experience with the US market , they had previously attempted to contract with Atari for the system 's distribution in 1983 . However , a fiasco involving
Coleco and Donkey Kong soured the relationship between the two during the negotiations , and Atari refused to back Nintendo 's console . In 1983 - 1985 , a
large scale recession in video game sales hit the market which amounted to a 97 % decrease primarily in the North American area . The recession known as the ``
video game crash of 1983 '' was caused by a few main factors including the flooding of the console market , competition of home computers , inflation , and loss
of publishing control . The video game crash of 1983 soon took out not only Atari , but the vast majority of the American market itself . Over time , dominance
in the market shifted from America to Japan . Nintendo began exporting to America and had virtually only one major competitor in the market , Sega , which was
another Japanese company .
</item 17>

<item 18>
History of Nintendo
Konami , the first third - party company that was allowed to make cartridges for the Famicom , would later circumvent this rule by creating a spinoff company ,
Ultra Games , to release additional games in a single year . Other manufacturers soon employed the same tactic . Also in 1985 , Super Mario Bros. was released
for the Famicom in Japan and became a large success . Nintendo test marketed the Nintendo Entertainment System in the New York area on October 18 , 1985 . They
expanded the test to Los Angeles in February 1986 , followed by tests in Chicago and San Francisco . They would go national by the end of 1986 , along with 15
games , sold separately . In the US and Canada , it outsold its competitors by a wide margin . This was also the year that Metroid and Super Mario Bros. 2 ( the
Japanese version ) were released . In 1987 , The Legend of Zelda was released to much critical acclaim . In 1988 , Nintendo of America unveiled Nintendo Power ,
a monthly news and strategy magazine from Nintendo that served to advertise new games .
</item 18>

<item 19>
History of Nintendo
The first issue published was the July / August edition , which spotlighted the NES game Super Mario Bros. 2 . Nintendo Power has since ceased publication with
its December 2012 edition . Game Boy and Super NES ( edit ) Main articles : Game Boy and Super Nintendo Entertainment System The original Game Boy In 1989 ,
Nintendo ( which had seen a large amount of success from the Game & Watch ) released the Game Boy ( both created by Gunpei Yokoi ) , along with the accompanying
game Tetris . Due to the price , the game and its durability ( unlike the prior Microvision from Milton Bradley Company , which was prone to static and screen
rot ) , the Game Boy line sold extremely well , eventually amassing sales of 118 million units . Later , Super Mario Land was also released for the Game Boy ,
which sold 14 million copies worldwide . 1989 was also the year that Nintendo announced a sequel to the Famicom , to be called the Super Famicom . The last
major first - party game for the NES , Super Mario Bros. 3 , was released in early 1990 , and went on to sell over 18 million units .
</item 19>

<item 20>
History of Nintendo
The massively popular Donkey Kong was created in 1981 , with Shigeru Miyamoto as its mastermind , and released in the arcades and on the Atari 2600 ,
Intellivision , and ColecoVision video game systems ( although Nintendo themselves generally had no involvement with these early console ports ) . This release
method would be used on several later Nintendo arcade games of this same period , including the original Mario Bros. ( not to be confused with the later Super
Mario Bros . ) In addition to this arcade and dedicated console game activity , Nintendo was testing the consumer handheld video game waters with the Game &
Watch . Game & Watch and Nintendo Entertainment system ( edit ) Main articles : Game & Watch , Nintendo Entertainment System , and History of the Nintendo
Entertainment System Game & Watch or G&W is a line of handheld electronic games produced by Nintendo from 1980 to 1991 . Created by game designer Gunpei Yokoi ,
each Game & Watch features a single game to be played on an LCD screen in addition to a clock and / or an alarm . It was the earliest Nintendo product to garner
major success , with 43.4 million units sold worldwide .
</item 20>
=== END ITEM id=e79b213a885f9a27 ===

=== ITEM id=43bc24ed3b120083 ===
Gold sentences and facts:
Sentence 0:  He has had a cameo acting role as a tailor in The Wolf of Wall Street, and The Good Shepherd.
  Fact 0.0: The person referred to as 'He' has had a cameo acting role as a tailor in The Wolf of Wall Street.
  Fact 0.1: The person referred to as 'He' has had a cameo acting role as a tailor in The Good Shepherd.
Sentence 1: The Wolf of Wall Street is a 2013 American biographical black comedy crime film directed by Martin Scorsese and written by Terence Winter, based on the memoir of the same name by Jordan Belfort.
  Fact 1.0: The Wolf of Wall Street is a 2013 film.
  Fact 1.1: The Wolf of Wall Street is American.
  Fact 1.2: The Wolf of Wall Street is a biographical black comedy crime film.
  Fact 1.3: The Wolf of Wall Street was directed by Martin Scorsese.
  Fact 1.4: The Wolf of Wall Street was written by Terence Winter.
  Fact 1.5: The Wolf of Wall Street is based on the memoir of the same name by Jordan Belfort.

Retrieved items:
<item 1>
McFarland, USA
McFarland, USA (also known as McFarland) is a 2015 American sports drama film directed by Niki Caro, produced by Mark Ciardi and Gordon Gray, written by
Christopher Cleveland, Bettina Gilois and Grant Thompson with music composed by Antônio Pinto.

 The film was co-produced by Walt Disney Pictures and Mayhem Pictures.

 Based on the true story of a 1987 cross country team from a mainly Latino high school in McFarland, California, the film stars Kevin Costner as Jim White, the
school's coach, who leads the team to win a state championship.

 The film also stars Maria Bello and Morgan Saylor.
</item 1>

<item 2>
The Man from Snowy River (1982 film)
The Man from Snowy River is a 1982 Australian drama film based on the Banjo Paterson poem "The Man from Snowy River".

 The film had a cast including Kirk Douglas in a dual role as the brothers Harrison (a character who appeared frequently in Paterson's poems) and Spur, Jack
Thompson as Clancy, Tom Burlinson as Jim Craig, Sigrid Thornton as Harrison's daughter Jessica, Terence Donovan as Jim's father Henry Craig, and Chris Haywood
as Curly.
</item 2>

<item 3>
The Wolf of Wall Street (2013 film)
The film marks the director's fifth collaboration with DiCaprio, after "Gangs of New York" (2002), "The Aviator" (2004), "The Departed" (2006) and "Shutter
Island" (2010), as well as his second collaboration with Winter after the television series "Boardwalk Empire" (2010–14).
</item 3>

<item 4>
Rick Ray
Rick Ray is an American filmmaker best known for his 2006 documentary film 10 Questions for the Dalai Lama which he wrote, filmed and directed.

 His documentary "Lynching Charlie Lynch", about the trials of former medical marijuana dispensary owner Charles C. Lynch, premiered at the 2011 San Luis Obispo
International Film Festival on March 9.
</item 4>

<item 5>
Leonard Schrader
Leonard Schrader (November 30, 1943 – November 2, 2006) was an American screenwriter and director, most notable for his ability to write Japanese language films
and for his many collaborations with his brother, Paul Schrader.

 He earned an Academy Award Nomination for the screenplay he wrote for the film "Kiss of the Spider Woman".
</item 5>

<item 6>
The Wolf of Wall Street (2013 film)
The Wolf of Wall Street is a 2013 American biographical black comedy crime film directed by Martin Scorsese and written by Terence Winter, based on the memoir
of the same name by Jordan Belfort.

 It recounts Belfort's perspective on his career as a stockbroker in New York City and how his firm Stratton Oakmont engaged in rampant corruption and fraud on
Wall Street that ultimately led to his downfall.

 Leonardo DiCaprio (who was also a producer) stars as Belfort, with Jonah Hill as his business partner and friend Donnie Azoff, Margot Robbie as his wife Naomi
Lapaglia and Kyle Chandler as Patrick Denham, the FBI agent who tries to bring him down.

 Matthew McConaughey, Rob Reiner, Jon Favreau, Joanna Lumley and Jean Dujardin also star.
</item 6>

<item 7>
The Silent Historian
The Silent Historian (original title: "Het zwijgen van Loe de Jong [The Silence of Loe de Jong]") is a 2011 Dutch documentary film by Simonka de Jong, shown as
part of the January 2012 New York Jewish Film Festival, presented in partnership with Jewish Museum and Film Society of Lincoln Center.
</item 7>

<item 8>
Loveleen Tandan
Loveleen Tandan is an Indian film director and casting director.

 She is the "Co-Director: India" of the four time Golden Globe, seven time BAFTA Award and eight Academy Award winning (including best picture) "Slumdog
Millionaire" (2008), for which she shared a New York Film Critics Online Award, Rotterdam International Film Festival Award and Amanda Awards, Norway, of "Best
Director" with Danny Boyle.

 She has also been the Casting Director for several other films, including the Golden Lion winning and Golden Globe nominated "Monsoon Wedding" (2001) and the
BAFTA Award nominated "Brick Lane" (2007).

 She has been a Casting Consultant for the Gotham Award and Independent Spirit Award nominated film "The Namesake" (2007).
</item 8>

<item 9>
The Life of Emile Zola
The Life of Emile Zola is a 1937 American biographical film about French author Émile Zola, played by Paul Muni and directed by William Dieterle.

 It has the distinction of being the second biographical film to win the Oscar for Best Picture.

 It premiered at the Los Angeles Carthay Circle Theatre to great success both critically and financially.

 Contemporary reviews cited it the best biographical film made up to that time.

 In 2000, it was selected for preservation in the United States National Film Registry by the Library of Congress as being "culturally, historically, or
aesthetically significant".
</item 9>

<item 10>
Dash and Lilly
Dash and Lilly is a 1999 Emmy and Golden Globe Award-nominated biographical television film about writers Dashiell Hammett and Lillian Hellman.

 The film was directed by actress Kathy Bates and written by Jerrold L. Ludwig.

 It stars Sam Shepard and Judy Davis.
</item 10>

<item 11>
Leonard Logsdail
Leonard Logsdail (born September 11, 1950 in London, England) is a bespoke tailor, based in Manhattan, New York, specializing in men's suits.

 He is described as one of the finest bespoke tailors in the men’s suit business.

 All of Logsdail's suits are crafted and perfected on-site in his New York City location.

 He is credited for making Savile Row tailoring a local option in New York.

 Logsdail is known for creating high-end suits, including lining jackets with Hermes silk scarves.

 CNBC talk show host, economist and fashion icon Larry Kudlow has his suits made by Leonard Logsdail.

 Logsdail has created suits for award-winning films, and is recognized as one of cinema's most sought-after tailors.

 Logsdail has collaborated with esteemed film directors Steven Spielberg, Robert de Niro, Oliver Stone, Ridley Scott, and Martin Scorcese.

 He has had a cameo acting role as a tailor in The Wolf of Wall Street, and The Good Shepherd.
</item 11>

<item 12>
Selma (film)
Selma is a 2014 American historical drama film directed by Ava DuVernay and written by Paul Webb.

 It is based on the 1965 Selma to Montgomery voting rights marches led by James Bevel, Hosea Williams, Martin Luther King, Jr. and John Lewis.

 The film stars actors David Oyelowo as King, Tom Wilkinson as President Lyndon B. Johnson, Tim Roth as George Wallace, Carmen Ejogo as Coretta Scott King and
Common as Bevel.
</item 12>

<item 13>
A Walk in the Woods (film)
A Walk in the Woods is a 2015 American biographical comedy-drama film directed by Ken Kwapis, based on the 1998 book/memoir of the same name by Bill Bryson.

 The film stars Robert Redford, Nick Nolte and Emma Thompson.

 The film was released on September 2, 2015, by Broad Green Pictures.
</item 13>

<item 14>
The Straight Story
The Straight Story is a 1999 internationally co-produced biographical road drama film directed by David Lynch.

 The film was edited and produced by Mary Sweeney, Lynch's longtime partner and co-worker.

 She co-wrote the script with John E. Roach.

 The film is based on the true story of Alvin Straight's 1994 journey across Iowa and Wisconsin on a lawn mower.

 Alvin (Richard Farnsworth) is an elderly World War II veteran who lives with his daughter Rose (Sissy Spacek), a kind woman with an intellectual disability.

 When he hears that his estranged brother Lyle (Harry Dean Stanton) has suffered a stroke, Alvin makes up his mind to go visit him and hopefully make amends
before he dies.

 Because Alvin's legs and eyes are too impaired for him to receive a driving license, he hitches a trailer to his recently purchased thirty-year-old John Deere
110 Lawn Tractor, having a maximum speed of about 5 miles per hour, and sets off on the 240 mile journey from Laurens, Iowa to Mount Zion, Wisconsin.
</item 14>

<item 15>
Lovelace (film)
Lovelace is a 2013 American biographical drama film about porn actress Linda Boreman, better known as Linda Lovelace, star of "Deep Throat", a seminal 1972 film
at the forefront of the Golden Age of Porn.

 "Lovelace" covers her life from age 20 to 32.

 Directed by Rob Epstein and Jeffrey Friedman, the film was written by Andy Bellin and stars Amanda Seyfried, Peter Sarsgaard, Sharon Stone, Adam Brody, James
Franco, Chloë Sevigny, and Juno Temple.

 The film had its world premiere on January 22, 2013, at the 2013 Sundance Film Festival and opened in a U.S. limited release on August 9, 2013.
</item 15>

<item 16>
Million Dollar Arm
Million Dollar Arm is a 2014 American biographical sports drama film directed by Craig Gillespie and produced by Walt Disney Pictures from a screenplay written
by Thomas McCarthy.

 The film is based on the true story of baseball pitchers Rinku Singh and Dinesh Patel who were discovered by sports agent J. B. Bernstein after winning a
reality show competition.
</item 16>

<item 17>
Brian Ralston
Brian Ralston (born April 12, 1974) is a composer and musician living in Los Angeles.

 Ralston is a graduate of the University of Arizona and the USC Thornton School of Music Scoring for Motion Pictures and Television program.

 Brian's latest film is the 2017 drama Rose starring Cybill Shepherd, James Brolin and Pam Grier.

 In 2012 he scored the 20th Century Fox inspirational sports film Crooked Arrows, starring Brandon Routh, directed by Steve Rash.

 He has also composed music for the television series "Angel" (Season 4) and scores to the theatrical motion pictures "9/Tenths", directed by Bob Degus
("Pleasantville") starring Gabrielle Anwar, Henry Ian Cusick and Dave Ortiz, the Magnolia Pictures teen heist movie Graduation directed by Mike Mayer and
starring Adam Arkin, Shannon Lucio, Chris Marquette, Riley Smith and Chris Lowell, and the dramatic feature Don't Fade Away directed by Luke Kasdan, starring
Beau Bridges, Mischa Barton and Ryan Kwanten.
</item 17>

<item 18>
Dying of the Light (film)
Dying of the Light is a 2014 American psychological thriller film written and directed by Paul Schrader and starring Nicolas Cage, Anton Yelchin and Irène Jacob
about a government agent who must track down and kill a terrorist before he loses his full memory from a disease.

 It was released theatrically and through VOD formats by Lionsgate on December 5, 2014.

 The film received extremely negative reviews, with controversy surrounding the heavy tampering and reediting of the footage by the studio, who denied Schrader
final-cut privilege and led him and principal members of the cast to disown the released version and campaign against it.
</item 18>

<item 19>
Rick Carter
Rick Carter (born 1950) is an American production designer and art director.

 He is known for his work in the film "Forrest Gump", which earned him an Oscar nomination, as well as numerous nominations of other awards for his work in
"Amistad" and "A.I. Artificial Intelligence".

 Other films include "Cast Away", "War of the Worlds", "What Lies Beneath", "Jurassic Park", "Avatar", and "Back to the Future Part II" and "Part III".

 Many of the films that he has worked on are directed by Steven Spielberg or Robert Zemeckis.

 For his part in the Art Direction of "Avatar", he was awarded the Academy Award for Best Production Design alongside Robert Stromberg and Kim Sinclair.

 In 2013, Carter won his second Academy Award, for production design on Steven Spielberg's biopic, "Lincoln".
</item 19>

<item 20>
Us (film)
Us is a 1991 television movie broadcast on CBS, produced, written and directed by Michael Landon.

 Landon also starred in the film, along with Barney Martin and Casey Peterson.

 It was a pilot for what would have been Landon's fourth consecutive television series; Landon's death that year precluded its going ahead.

 Landon played Jeff Hayes, a man just released from prison after serving many years due to being wrongfully convicted of killing a wealthy man's wife.
</item 20>
=== END ITEM id=43bc24ed3b120083 ===

=== ITEM id=8b6e23d06e4d46c9 ===
Gold sentences and facts:
Sentence 0: The Nassau Herald is a weekly newspaper serving the Five Towns communities of Nassau County – Lawrence, Woodmere, Hewlett, Cedarhurst, Inwood and Atlantic Beach.
  Fact 0.0: The Nassau Herald is a weekly newspaper.
  Fact 0.1: The Nassau Herald serves the Five Towns communities of Nassau County.
  Fact 0.2: The Five Towns communities of Nassau County are Lawrence, Woodmere, Hewlett, Cedarhurst, Inwood, and Atlantic Beach.
Sentence 1: Lawrence is a village in Nassau County, New York in the United States.
  Fact 1.0: Lawrence is a village.
  Fact 1.1: Lawrence is in Nassau County, New York, United States.
Sentence 2:  As of the 2010 United States Census, the village population was 6,483.
  Fact 2.0: As of the 2010 United States Census, the population of the village of Lawrence was 6,483.

Retrieved items:
<item 1>
Old Country Road
Old Country Road is a major east–west thoroughfare through central Nassau County and extending into western Suffolk County on Long Island, New York.

 It serves many of the major shopping centers in central Nassau County including Roosevelt Field Mall.

 The road also forms part of the border between the towns of Hempstead and North Hempstead.

 In Nassau County, Old Country Road is county-maintained as the unsigned County Route 25 (CR 25) west of Round Swamp Road.
</item 1>

<item 2>
Ronkonkoma (LIRR station)
Ronkonkoma is a major railroad station and transportation hub along the Main Line of the Long Island Rail Road in Ronkonkoma, New York.

 The station is the eastern terminus of the Ronkonkoma Branch and the western terminus of the out Branch.
</item 2>

<item 3>
Long Island Electric Railway
The Long Island Electric Railway was a streetcar company operating in Brooklyn, Queens, and Nassau County, New York, United States between 1894 and 1926.

 The company was partially owned by the Long Island Consolidated Electric Companies, a holding company for the Long Island Rail Road and partially by August
Belmont and the Interborough Rapid Transit Company.

 It connected the east end of the Fulton Street El at Crescent Street station in City Line, Brooklyn with Jamaica, Queens, and ran from there to the Nassau
County line at Queens Village and to Far Rockaway, Queens via Nassau County.

 It also had a connection to Belmont Park.

 The New York and Long Island Traction Company used trackage rights over its line from Crescent Street to Queens Village.
</item 3>

<item 4>
Anton Media Group
Anton Media Group, formerly Anton Community Newspapers, and also known by its legal name Long Island Community Newspapers, Inc. is a print media company based
in Mineola, NY on Long Island in Nassau County and produces 17 weekly newspapers in Nassau County as well as "Long Island Weekly" and special sections such as
Healthy Living, Camp & School, and Dining Guides.

 Anton Community Newspapers is one of the largest privately owned newspaper companies in New York State.
</item 4>

<item 5>
New York State Route 108
New York State Route 108 (NY 108) is a 1.72 mi north–south state highway located on the Suffolk County side of the Suffolk–Nassau county line on Long Island,
New York, in the United States.

 It is a spur route connecting NY 25A in Cold Spring Harbor to the Cold Spring Harbor station on the Long Island Rail Road's Port Jefferson Branch via Harbor
Road.

 Harbor Road terminates at an intersection with Woodbury Road, on the Nassau County line, which carries County Route 11 to the east and unsigned County Route 12
to the west.

 NY 108, assigned in the early 1930s, is the shortest state highway on Long Island.
</item 5>

<item 6>
Lawrence, Nassau County, New York
Lawrence is a village in Nassau County, New York in the United States.

 As of the 2010 United States Census, the village population was 6,483.
</item 6>

<item 7>
East Lyme High School
East Lyme High School is a high school located in the Flanders Village region of East Lyme, Connecticut.

 It is operated by East Lyme Public Schools.

 The mascot is Sven the Viking.

 Students from the town of Salem, Connecticut in grades 9 through 12 attend high school in East Lyme (as they have no high school of their own); this will be
the case until at least 2016 when the current co-op agreement between the two towns expires.
</item 7>

<item 8>
Outer barrier
The outer barrier, also known as the Long Island and New York City barrier islands, refers to the string of barrier islands that divide the lagoons south of
Long Island, New York from the Atlantic Ocean.

 These islands include Coney Island, Long Beach Barrier Island, Island Park, Jones Beach Island, Fire Island and Westhampton Island.

 The outer barrier extends 75 mi along the South Shore of Long Island, from Rockaway Beach on the New York City/Nassau County border from Long Beach Barrier
Islands' western edge, to Suffolk County's east end of Shinnecock Bay.
</item 8>

<item 9>
Newshold
Newshold SGPS is a Luso-Angolan media group, owned by Pineview Overseas, a Panama-based company, whose shareholders are powerful Angolan figures including
tycoon Alvaro Sobrinho, who represents the Madalena family in this group.

 The company headquarters is in Lisbon.

 It has a share of 15.08% in Cofina, which owns the daily sales leader, the "Correio da Manhã", the largest-circulation Lisbon based tabloid.

 Newshold controls 97% of "Sol", Portugal's third largest weekly newspaper, fully owns daily newspaper "i" and owns minor stakes in two leading magazines,
"Visão" and "Expresso".
</item 9>

<item 10>
Great Neck School District
The Great Neck School District is a comprehensive community public school district primarily serving students in Great Neck, New York.

 It also serves students in some parts of Manhasset and New Hyde Park.

 It is Union Free School District Number 7 in the Town of North Hempstead, Nassau County, New York, United States, on Long Island.
</item 10>

<item 11>
Village School (Great Neck, New York)
Village School (also known as VS) is an American long-established public alternative school.

 It is a member of Coalition of Essential Schools and is located in the village of Great Neck, New York, serving students in grades 8 through 12.

 Village School is one of three high schools in the Great Neck School District, which includes Great Neck North High School and Great Neck South High School.

 Village School offers its 39 students an outdoor education program, college preparatory program, and inclusion of students with disabilities.
</item 11>

<item 12>
Floral Park, New York
Floral Park is an incorporated village in Nassau County, New York, United States, on Long Island.

 The neighborhood of Floral Park in the New York City borough of Queens, is adjacent to the village.

 The village is at the western border of Nassau County, and is located mainly in the Town of Hempstead, while the section north of Jericho Turnpike is within
the Town of North Hempstead.

 The population as of the US Census of 2010 is 15,863.
</item 12>

<item 13>
Great Neck, New York
Great Neck is a region on Long Island, New York, that covers a peninsula on the North Shore of Long Island, which includes the villages of Great Neck, Great
Neck Estates, Great Neck Plaza, and others, as well as an area south of the peninsula near Lake Success and the border territory of Queens.

 The incorporated village of Great Neck had a population of 9,989 at the 2010 census, while the larger Great Neck area comprises a residential community of some
40,000 people in nine villages and hamlets in the town of North Hempstead, of which Great Neck is the northwestern quadrant.

 Great Neck has five ZIP Codes (11020–11024), and one school district.
</item 13>

<item 14>
Miracle Mile (Manhasset)
The Miracle Mile is a prominent shopping district in Manhasset on the North Shore of Long Island in Nassau County, New York.

 The area along Northern Boulevard is well known for its high-end premium open-air shopping center, the Americana Manhasset.
</item 14>

<item 15>
Grand Central Parkway
The Grand Central Parkway (GCP) is a 14.61-mile (23.51 km) long parkway that stretches from the Triborough Bridge in New York City to Nassau County on Long
Island.

 At the Queens–Nassau border, it becomes the Northern State Parkway, which runs across the northern part of Long Island through Nassau County and into Suffolk
County, where it ends in Hauppauge.

 The westernmost stretch (from the Triborough Bridge to exit 4) also carries a short stretch of Interstate 278 (I-278).

 The parkway runs through Queens and passes the Cross Island Parkway, Long Island Expressway, LaGuardia Airport and Citi Field, home of the New York Mets.

 The parkway is designated New York State Route 907M (NY 907M), an unsigned reference route.

 Despite its name, the Grand Central Parkway was not named after Grand Central Terminal.
</item 15>

<item 16>
Nassau Herald
The Nassau Herald is a weekly newspaper serving the Five Towns communities of Nassau County – Lawrence, Woodmere, Hewlett, Cedarhurst, Inwood and Atlantic
Beach.

 It is part of the Long Island Herald newspaper chain, which includes The Jewish Star and The Oyster Bay Guardian is owned by Richner Communications, and covers
Nassau County, New York.
</item 16>

<item 17>
Ronkonkoma, New York
Ronkonkoma ( ) is a hamlet and census-designated place (CDP) on Long Island in the Town of Islip, New York, United States.

 The population of the CDP was 19,082 at the 2010 census.
</item 17>

<item 18>
Old Homer Village Historic District
Old Homer Village Historic District is a national historic district located at Homer in Cortland County, New York.

 The district includes the historic core of the village of Homer centered on the village green.

 It includes a mix of residential, commercial, civic, and religious structures.

 Residences are primarily 2-story frame structures and commercial structures are 2- and 3-story structures constructed of brick.

 Included within the district is the Homer Town Hall (1908), the 3 ⁄ -story Jebediah Barber building (1863), 3-story Brockway Block (1887–1888), and residences
dating to the 1810s.

 Also located within the district boundaries is the U.S. Post Office (Homer, New York).
</item 18>

<item 19>
The Hudson Reporter
The Hudson Reporter is a newspaper chain based in Hudson County, New Jersey.

 It is the only weekly newspaper chain in Hudson County and one of only two newspaper companies in this busy metropolitan area.

 "The Hudson Reporter" publications focus on local politics and community news.

 In addition to articles written by the staff, the papers print readers' letters to the editor.

 The oldest newspaper in the chain is the "Hoboken Reporter", founded in 1983.
</item 19>

<item 20>
New Rochelle Harbor (Long Island Sound)
New Rochelle Harbor is the name of a harbor located along Long Island Sound in the city of New Rochelle in Westchester County, New York.

 The Davenport Neck peninsula off the mainland divides New Rochelle's waterfront into two bays; the westerly referred to as New Rochelle Harbor and the easterly
as Echo Bay.
</item 20>
=== END ITEM id=8b6e23d06e4d46c9 ===
