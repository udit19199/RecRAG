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

=== ITEM id=683d3ef2005188f1 ===
Gold sentences and facts:
Sentence 0: KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures, LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
  Fact 0.0: KKVU (104.5 FM, 'U 104.5') is a commercial radio station.
  Fact 0.1: KKVU is licensed to Stevensville, Montana.
  Fact 0.2: KKVU serves the Missoula, Montana area.
  Fact 0.3: KKVU is owned by Simmons Media Ventures, LLC.
  Fact 0.4: KKVU is owned through licensee Missoula Broadcasting Company, LLC.
  Fact 0.5: KKVU airs an Adult Top 40 music format.
Sentence 1: Stevensville is a village in Berrien County in the U.S. state of Michigan. The village lies within Lincoln Township. The population was 1,142 at the 2010 census.
  Fact 1.0: Stevensville is a village in Berrien County in the U.S. state of Michigan.
  Fact 1.1: Stevensville lies within Lincoln Township.
  Fact 1.2: The population of Stevensville was 1,142 at the 2010 census.

Retrieved items:
<item 1>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 1>

<item 2>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 2>

<item 3>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 3>

<item 4>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 4>

<item 5>
KQSC
KQSC (1530 AM) is a radio station licensed to broadcast from Colorado Springs, Colorado, United States, with a daytime power of 15,000 watts, and can be heard
by day from the outskirts of Denver to the state's border with New Mexico.
</item 5>

<item 6>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 6>

<item 7>
CFVS-DT
CFVS-DT (branded on-air as V Abitibi-Témiscamingue) is a French language television station affiliated with V, serving Quebec's Abitibi-Témiscamingue region
that is licensed to Val-d'Or, Quebec, Canada. It broadcasts a digital signal on UHF channel 15 (or virtual channel 25.1 via PSIP) from a transmitter near Route
Québec Lithium in La Corne, and operates a rebroadcaster in Rouyn-Noranda (CFVS-DT-1) on UHF channel 20. Both transmitters flash-cut to digital on September 1,
2011.
</item 7>

<item 8>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 8>

<item 9>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 9>

<item 10>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 10>
=== END ITEM id=683d3ef2005188f1 ===

=== ITEM id=6bf6a3254ce912ef ===
Gold sentences and facts:
Sentence 0: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 0.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 0.1: Nissan, then known as Datsun, introduced larger cars.
  Fact 0.2: Toyota introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and the Datsun 810.
  Fact 0.3: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, power windows and central locking.
  Fact 0.4: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 0.5: A decade after the 1973 oil crisis, Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 0.6: Honda, Toyota and Nissan opened US assembly plants.
  Fact 0.7: Honda, Toyota and Nissan established luxury divisions (Acura, Lexus and Infiniti, respectively).
  Fact 0.8: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands.
Sentence 1: Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
  Fact 1.0: Scion is a discontinued marque of Toyota that started in 2003.
  Fact 1.1: Scion was designed as an extension of Toyota's efforts to appeal towards younger customers.
  Fact 1.2: The Scion brand primarily featured sports compact vehicles.
  Fact 1.3: The Scion sports compact vehicles were primarily badge engineered from Toyota's international models.
  Fact 1.4: The Scion brand featured a simplified 'pure price' model.
  Fact 1.5: The Scion brand eschewed trim levels in favor of offering a single trim for each vehicle.
  Fact 1.6: The Scion brand offered a range of factory and aftermarket options for buyers to personalize their vehicle.
  Fact 1.7: The 'Scion' name means the descendant of a family or heir.
  Fact 1.8: The 'Scion' name refers both to the brand's cars and their owners.
  Fact 1.9: The Scion brand first soft launched in the United States at selected Toyota dealers in California in June 2003.
  Fact 1.10: The Scion brand expanded nationwide in the United States by February 2004.
  Fact 1.11: In 2010, Scion expanded into Canada.
  Fact 1.12: To target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
Sentence 2: This race is considered one of Jim Clark's greatest performances in Formula One. He led the race until lap 12 when he picked up a puncture and lost an entire lap. He then spent the next 48 laps recovering through the field, taking the lead on lap 60, and pulled away. But on the final lap, a faulty fuel pump allowed Jack Brabham and Surtees to pass the Scotsman and finish first and second, with Surtees ahead by less than a car length at the line. This was the second victory for the Honda F1 team, and the last for the factory team until Jenson Button won the 2006 Hungarian Grand Prix. Some fans and journalists still consider this race to be, in terms of race action and excitement, the greatest Grand Prix of all time.
  Fact 2.0: This race is considered one of Jim Clark's greatest performances in Formula One.
  Fact 2.1: Jim Clark led the race until lap 12, when he picked up a puncture and lost an entire lap.
  Fact 2.2: Jim Clark then spent the next 48 laps recovering through the field.
  Fact 2.3: Jim Clark took the lead on lap 60 and pulled away.
  Fact 2.4: On the final lap, a faulty fuel pump allowed Jack Brabham and Surtees to pass Jim Clark.
  Fact 2.5: Jack Brabham and Surtees finished first and second.
  Fact 2.6: Surtees finished ahead of Jim Clark by less than a car length at the line.
  Fact 2.7: This was the second victory for the Honda F1 team.
  Fact 2.8: This was the last victory for the factory Honda team until Jenson Button won the 2006 Hungarian Grand Prix.
  Fact 2.9: Some fans and journalists still consider this race to be the greatest Grand Prix of all time in terms of race action and excitement.

Retrieved items:
<item 1>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 1>

<item 2>
Samcor
Ford South Africa was based in Port Elizabeth (now part of the Eastern Cape province) and had been operating since 1923. In the early 1980s, it had both a
vehicle assembly plant and an engine plant in Struandale, together with an older assembly plant in Neave. After the merger with Sigma and the formation of
Samcor, the engine plant continued to be operated by Samcor and in 2015 is still operating under Ford ownership. Both the assembly plants were closed and all
vehicle production transferred to Samcor's Silverton Assembly Plant in Pretoria. The Struandale assembly plant was subsequently sold to Delta Motor Corporation
(General Motors).
</item 2>

<item 3>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 3>

<item 4>
Scion xD
The Scion xD is a five-door subcompact hatchback marketed in the U.S. and Canada by Japanese manufacturer Toyota beginning with the 2008 model year — replacing
the xA. The Scion xD and the second generation xB were first shown to the public on February 8, 2007 at the Chicago Auto Show. The xD appeared in Scion
showrooms in mid-2007 in the USA and in 2011 for Canada. The Scion xD was discontinued in 2014, and was succeeded by the Toyota C-HR in 2017.
</item 4>

<item 5>
Janesville Assembly Plant
Janesville Assembly Plant is a former automobile factory owned by General Motors located in Janesville, Wisconsin. Opened in 1919, it was the oldest operating
GM plant when it was largely idled in December 2008, and ceased all remaining production on April 23, 2009. The demolition of the plant began in April 2018.
</item 5>

<item 6>
Toyota
From September 1947, Toyota's small - sized vehicles were sold under the name ``Toyopet ''(トヨペット). The first vehicle sold under this name was the Toyopet SA,
but it also included vehicles such as the Toyopet SB light truck, Toyopet Stout light truck, Toyopet Crown, Toyopet Master, and the Toyopet Corona. The word``
Toyopet (Japanese article)'' was a nickname given to the Toyota SA due to its small size, as the result of a naming contest the Toyota Company organized in
1947. However, when Toyota eventually entered the American market in 1957 with the Crown, the name was not well received due to connotations of toys and pets.
The name was soon dropped for the American market, but continued in other markets until the mid-1960s.
</item 6>

<item 7>
Short Scion
The Short S.16 Scion and Scion II were 1930s British two-engine, cantilever monoplanes built by Short Brothers and (under licence) by Pobjoy Airmotors and
Aircraft Ltd. in Rochester, Kent between 1933 and 1937. Altogether 22 Scion/Scion II aircraft were built and they provided useful service to operators working
from small airstrips/water courses in many parts of the globe, including Europe, the Near and Middle East, Sierra Leone, Papua New Guinea and Australia. Many
were impressed into the RAF during the Second World War, providing pilot ferry services, anti-aircraft co-operation and radar calibration duties. Of the
civilian Scions, at least two were still operating in Australia in 1966, one having been re-engined with de Havilland Gipsy Minor engines.
</item 7>

<item 8>
Scion (automobile)
Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion
brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed
trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their
vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the
United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into
Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
</item 8>

<item 9>
Toyota Racing Development
Toyota Racing Development (also known by its abbreviation TRD) is the in - house tuning shop for all Toyota, Lexus and formerly Scion cars. TRD is responsible
both for improving street cars for more performance and supporting Toyota's racing interests around the world. TRD produces various tuning products and
accessories, including performance suspension components, superchargers, and wheels. TRD parts are available through Toyota dealers, and are also available as
accessories on brand - new Toyotas and Scions. Performance parts for Lexus vehicles are now labeled as F - Sport and performance Lexus models are labeled F to
distinguish Lexus's F division from TRD.
</item 9>

<item 10>
Scion Fuse
The Scion Fuse is a concept car created under one of Toyota's brands, Scion. The Fuse was built by Five Axis Models in Huntington Beach, CA with assistance from
MillenWorks. It was first introduced at the 2006 New York International Auto Show. According to Scion, the Fuse is a 2-door coupe with 4 seats and swan doors
for clearer ground clearance.
</item 10>
=== END ITEM id=6bf6a3254ce912ef ===

=== ITEM id=6f16bc9629c4acc0 ===
Gold sentences and facts:
Sentence 0: Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox. Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition, Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All Time.
  Fact 0.0: Martin Seamus 'Marty' McFly is a fictional character.
  Fact 0.1: Marty McFly is the main protagonist of the Back to the Future trilogy.
  Fact 0.2: Marty McFly is portrayed by actor Michael J. Fox.
  Fact 0.3: Marty also appears in the animated series.
  Fact 0.4: Marty is voiced by David Kaufman in the animated series.
  Fact 0.5: In the videogame by Telltale Games, Marty is voiced by A.J. Locascio.
  Fact 0.6: Fox voiced Marty's future counterparts at the end of the game.
  Fact 0.7: In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All Time.
Sentence 1: The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
  Fact 1.0: The character Jennifer was played by Claudia Wells in Back to the Future.
  Fact 1.1: Wells was not available to film the sequels for personal reasons.
  Fact 1.2: The role of Jennifer was recast to Elisabeth Shue.
  Fact 1.3: Wells reprised her role as Jennifer in Back to the Future: The Game.
  Fact 1.4: In the game, Wells played Jennifer as a punk rock version of her character.
  Fact 1.5: The opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place.
  Fact 1.6: The opening scene was re-shot rather than using the ending of Back to the Future.
  Fact 1.7: In the spin-off Back to the Future: The Animated Series, Jennifer was voiced by Cathy Cavadini.

Retrieved items:
<item 1>
List of Back to the Future characters
George Douglas McFly (portrayed by Crispin Glover in Back to the Future and by Jeffrey Weissman in Back to the Future Part II and Back to the Future Part III
and voiced by Michael X. Sommers in Back to the Future: The Game) is the father of Marty, Linda and Dave from the union with his wife Lorraine Baines McFly.
Although he is one of the main characters in the first movie, George only makes cameos in Back to the Future Part II and Back to the Future Part III.
</item 1>

<item 2>
List of Back to the Future characters
The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was
recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the
opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off
Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
</item 2>

<item 3>
List of Back to the Future characters
Marty (Jr.) and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 3>

<item 4>
Marty McFly
Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox.
Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition,
Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All
Time.
</item 4>

<item 5>
Back to the Future
Back to the Future is a 1985 American science - fiction adventure comedy film directed by Robert Zemeckis and written by Zemeckis and Bob Gale. It stars Michael
J. Fox as teenager Marty McFly, who is sent back in time to 1955, where he meets his future parents in high school and accidentally becomes his mother's
romantic interest. Christopher Lloyd portrays the eccentric scientist Dr. Emmett ``Doc ''Brown, Marty's friend who helps him repair the damage to history by
helping Marty cause his parents to fall in love. Marty and Doc must also find a way to return Marty to 1985.
</item 5>

<item 6>
Marty McFly
Marty McFly is the youngest of three children of George McFly and Lorraine Baines-McFly. He has a brother, Dave McFly, and a sister, Linda McFly. In addition,
he has an uncle, Joey, who is serving a prison sentence in 1985 and is denied parole.
</item 6>

<item 7>
Back to the Future Part II
On October 26, 1985, Dr. Emmett Brown arrives in his flying time machine and persuades Marty McFly and his girlfriend, Jennifer Parker, to come back to the
future with him to help their future children. Biff Tannen witnesses their departure. They arrive on October 21, 2015, where Doc electronically knocks out
Jennifer and leaves her asleep in an alley, explaining that she should not have too much knowledge of future events. He has Marty pose as his own son and
lookalike Marty Jr. to refuse an offer to participate in a robbery with Biff's grandson Griff, thus saving both of Marty's children from prison.
</item 7>

<item 8>
List of Back to the Future characters
Marty Jr. and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 8>

<item 9>
Back to the Future (franchise)
The "Back to the Future" franchise is an American science fiction–adventure comedy film series written and directed by Robert Zemeckis, produced by Bob Gale and
Neil Canton for Steven Spielberg's Amblin Entertainment, and distributed by Universal Pictures. The franchise follows the adventures of a high school student,
Marty McFly (Michael J. Fox), and an eccentric scientist, Dr. Emmett L. Brown (Christopher Lloyd), as they use a DeLorean time machine to time travel to
different periods in the history of Hill Valley, California.
</item 9>

<item 10>
Claudia Wells
Claudia Grace Wells (born July 5, 1966) is an American actress best known for her role as Jennifer Parker in the film Back to the Future (1985).
</item 10>
=== END ITEM id=6f16bc9629c4acc0 ===

=== ITEM id=22945f44e3bec8a9 ===
Gold sentences and facts:
Sentence 0: ]A 2001 Nissan Altima, 1N4DL01D81C212547 is the VIN of a blue rental car belonging to Alamo Rent a Car, that was found in the Portland International Jetport parking lot, following the September 11, 2001 attacks. It was issued a Massachusetts license plate 3335 VI.
  Fact 0.0: A 2001 Nissan Altima with VIN 1N4DL01D81C212547 is a blue rental car belonging to Alamo Rent a Car.
  Fact 0.1: The blue Nissan Altima rental car was found in the Portland International Jetport parking lot, following the September 11, 2001 attacks.
  Fact 0.2: The blue Nissan Altima rental car was issued a Massachusetts license plate 3335 VI.
Sentence 1: The 1933 Datsun Type 12 was a small car produced by the Nissan corporation. The name Datsun was used by DAT for their line of small cars. After the DAT corporation was absorbed into Nissan, these cars continued to be produced, and the original model name was maintained. The Type 12 was basically similar to the earlier 1932 Type 11, but had a larger engine.
  Fact 1.0: The 1933 Datsun Type 12 was a small car produced by the Nissan corporation.
  Fact 1.1: The name Datsun was used by DAT for its line of small cars.
  Fact 1.2: After the DAT corporation was absorbed into Nissan, the Datsun small cars continued to be produced.
  Fact 1.3: After the DAT corporation was absorbed into Nissan, the original model name of the small cars was maintained.
  Fact 1.4: The Datsun Type 12 was basically similar to the earlier 1932 Type 11.
  Fact 1.5: The Datsun Type 12 had a larger engine than the 1932 Type 11.

Retrieved items:
<item 1>
American Airlines Flight 11
Fifteen minutes into the flight, the hijackers injured at least three people (possibly killing one), forcibly breached the cockpit, and overpowered the captain
and first officer. Atta, an al - Qaeda member and licensed commercial pilot, took over the controls. Air - traffic controllers noticed the flight was in
distress when the crew was no longer responding. They realized the flight had been hijacked when Mohamed Atta's announcements for passengers were transmitted to
air traffic control. On board, flight attendants Amy Sweeney and Betty Ong contacted American Airlines, and provided information about the hijackers and
injuries to passengers and crew.
</item 1>

<item 2>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 2>

<item 3>
Mohamed Atta's Nissan
]A 2001 Nissan Altima, 1N4DL01D81C212547 is the VIN of a blue rental car belonging to Alamo Rent a Car, that was found in the Portland International Jetport
parking lot, following the September 11, 2001 attacks. It was issued a Massachusetts license plate 3335 VI.
</item 3>

<item 4>
Hyundai Aero City
The Hyundai Aero City (hangul:현대 에어로시티) is a heavy-duty single-decker bus built by Hyundai Motor Company and primarily used as a city bus and a intercity bus as
either a complete bus or a bus chassis. It is distinguishable by a front 'Aero City' badge, but the common Hyundai badge is usually on the rear. The model's
principal competitors is the Daewoo BS/BM bus series, but it also competed against the now-discontinued Kia AM bus series (originally Asia AM).
</item 4>

<item 5>
DMC DeLorean
Several special - edition DMC - 12 cars have been produced over the years, and the car is most notably featured as the time machine in the Back to the Future
film trilogy. Six DeLorean chassis were used during the production, along with one manufactured out of fiberglass for scenes where a full - size DeLorean was
needed to ``fly ''on - screen; only three of the cars still exist, with one that was destroyed at the end of Back to the Future Part III, two additional were
abandoned, and the fiberglass replica was scrapped. Universal Studios owns two of the remaining cars, occasionally putting them on display or using them for
other productions, and the last resides in a private collection after having been extensively restored. Beginning April 20, 2016, the official Back to the
Future DeLorean can be viewed at the Petersen Automotive Museum.
</item 5>

<item 6>
Toyopet Master
The Toyopet Master range also included the Masterline RR16 pickup, the Masterline RR17 van and the Masterline RR19 double pickup (with two rows of seats). They
were introduced in November 1955, originally only as a single-cab pickup and a van. The double pickup was added in August 1956, around which time the engine was
upgraded to provide . These replaced the SG commercial models and were the first car-based trucks to enter production in Japan. The Masterline commercial models
were carried over after the discontinuation of the Master. They were built until replaced by a new Crown-based Masterline in March 1959, for the Toyota Store
sales channel. A smaller Coronaline version was also developed to be sold through Toyopet dealers.
</item 6>

<item 7>
Duesenberg Model J
The Duesenberg Model J is a luxury automobile made by Duesenberg. Intended to compete with the most luxurious and powerful cars in the world, it was introduced
in 1928, the year before the stock market crash that led to the Great Depression. The Model J, available with a supercharger after 1932, was sold until 1937.
</item 7>

<item 8>
Lion (automobile)
The Lion was an automobile built in Adrian, Michigan, United States, by the Lion Motor Car Company from 1909-12. The Lion had a four-cylinder 40 hp engine, and
was available in at least three body types. The 1912 model cost $1,600 and came equipped with internal expanding brakes with drums of diameter. A fire in 1912
destroyed 150 cars in the factory, and the company never recovered and closed. Only two examples remain; one in a museum in Adrian, Michigan and another in
Australia.
</item 8>

<item 9>
Russell Motor Car Company
The Russell Motor Car Company was an automobile manufacturer in Toronto, Canada, that produced cars from 1904 to 1916. The company is considered to have
produced Canada's first successful automobile.
</item 9>

<item 10>
Adtranz
The company was created in 1996 in the merger of Daimler-Benz's and ABB's rail equipment manufacturing facilities. In 1999 DaimlerChrysler (now Daimler AG)
bought ABB's shares and changed its official name to "DaimlerChrysler Rail Systems". Bombardier Transportation acquired the company in 2001, at which time
Adtranz was the world's second largest manufacturer of such equipment. The acquisition significantly increased the size of Bombardier's rail industry holdings
making Bombardier the largest rail equipment manufacturer in the world.
</item 10>

<item 11>
Automeccanica
In 1988 it acquired its former "father" company, "Autokinitoviomihania Ellados" and the latter's factory in Thiva. Automeccanica went out of the
car-construction business in 1995.
</item 11>

<item 12>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
</item 12>

<item 13>
Aerotech Consumer Aerospace
The company's headquarters are located in Cedar City, Utah and its products are sold mainly through US and international dealers. They specialize in APCP mid
and high power rocket motors, as well as supplying rocket kits designed around their motors.
</item 13>

<item 14>
Datsun 1500, 1600, 2000 Roadster
The Datsun 1500/1600/2000 Roadster, also known as the Datsun Fairlady in certain markets, is a sports car produced by Datsun in Japan from 1961 to 1970. It made
its debut at the Tokyo Motor show in 1961, several months before the roll-out of the MGB.
</item 14>

<item 15>
Nissan Armada
On February 10, 2016, Nissan unveiled the second generation Armada at the Chicago Auto Show, and went on sale in August 2016 as a 2017 model. This version is
based on the Nissan Patrol and Infiniti QX80, and is assembled in Japan, except for the Endurance V8 engine, which is assembled in Decherd, Tennessee. The
Armada grew in length and width, but the wheelbase and height were moderately reduced. In addition to the Endurance V8, a seven - speed transmission was
introduced to improve fuel economy, acceleration and torque, along with an increase in horsepower from 317 to 390 hp at 5,200 rpm. The exterior moderately
differs from the updated Patrol, that was introduced in early 2014. As with the previous generation, the Armada continued to offer 2WD and 4WD and available in
SV, SL, and Platinum trims.
</item 15>

<item 16>
Toyota Automobile Museum
The is a large museum showcasing Toyota's storied past. It is a large complex located in Nagakute city, a city close to Nagoya, Japan.
</item 16>

<item 17>
Automotive industry
Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5
Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France
3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China
1,715,871
</item 17>

<item 18>
BTR-4
The BTR-4 "Bucephalus" (BTR; / Bronetransporter, literally Armoured Transporter) is an amphibious 8x8 wheeled armoured personnel carrier (APC) designed in
Ukraine by the Kharkiv Morozov Machine Building Design Bureau (SOE KMDB) as a private venture. The prototype, which was designed as a private venture, was
unveiled at the Aviasvit 2006 exhibition held in Ukraine in June 2006. It is currently operated by Iraq, Kazakhstan, Nigeria, and Ukraine, with up to 500
vehicles produced for all operators. It is availible in multiple different configurations, including but not limited to an ambulance, armoured recovery vehicle,
and infantry support version. They have seen action in both the War in Donbass, and the capture of Jurf Al Nasr from ISIL.
</item 18>

<item 19>
White Motor Company
The White Motor Company was an American automobile, truck, bus and agricultural tractor manufacturer from 1900 until 1980. The company also produced bicycles,
roller skates, automatic lathes, and sewing machines. Before World War II, the company was based in Cleveland, Ohio. White Diesel Engine Division in
Springfield, Ohio, manufactured diesel engine generators, which powered U.S. military equipment and infrastructure, namely Army Nike and Air Force Bomarc launch
complexes, and other guided missile installations and proving grounds, sections of SAGE and DEW Line stations, radars, combat direction centers and other ground
facilities of the U.S. aerospace defense ring, such as the Texas Towers.
</item 19>

<item 20>
Ford Corsair
The name Ford Corsair was used both for a car produced by Ford of Britain between 1963 and 1970 and for an unrelated Nissan based automobile marketed by Ford
Australia between 1989 and 1992.
</item 20>

<item 21>
Holsman Automobile Company
The Holsman Automobile Company was an early United States automobile manufacturer in Chicago, Illinois, between 1901 and 1910. Founded by Henry K. Holsman, the
company produced a high wheeler automobile.
</item 21>

<item 22>
Hino Dutro
The Hino Dutro () is a light commercial truck shared with the Toyota Dyna, manufactured by Hino Motors. Like the Dyna and its twin Toyoace, the Dutro is built
on the U300 platform for standard cab, or U400 platform for the wide cab and offered in many different chassis type suitable for different purposes. The Dutro
took over from the earlier Ranger 2 (and Ranger 3), a badge-engineered version of Daihatsu's Delta series. Outside of Japan, it is also known as the '300
series'.
</item 22>

<item 23>
Infiniti J30
The Infiniti J30, or Nissan Leopard J Ferie in Japan, was a rear wheel drive luxury car. The J30 went into production on April 7, 1992 as a 1993 model to
replace the M30 (which was a coupe), and was launched in the United States after its competitor, the Lexus GS. The car was designed to slot between the smaller
G20 and the larger Q45, as Infiniti's first mid-size sedan to compete directly with the Acura Legend. Also, it was fairly small but featured rounded styling
uncharacteristic of the crowded executive car class, that is now reminiscent of a four-door coupé. Chief designer for the J30 was Jerry Hirshberg, president of
Nissan Design International (NDI) and exterior designer Doug Wilson in 1988-1989. Design work was frozen in 1989. In a promotional video produced in 1994, it
was referred to as a "personal luxury sedan" as attempt to define it as a four-door coupé. It has the round looks of the Nissan Altima/Bluebird U13.
</item 23>

<item 24>
1973 oil crisis
The crisis reduced the demand for large cars. Japanese imports, primarily the Toyota Corona, the Toyota Corolla, the Datsun B210, the Datsun 510, the Honda
Civic, the Mitsubishi Galant (a captive import from Chrysler sold as the Dodge Colt), the Subaru DL, and later the Honda Accord all had four cylinder engines
that were more fuel efficient than the typical American V8 and six cylinder engines. Japanese imports became mass-market leaders with unibody construction and
front-wheel drive, which became de facto standards.
</item 24>

<item 25>
Daihatsu Boon
The is a subcompact car produced by Japanese automaker Daihatsu since 2004, and also sold as the . The Passo is sold at "Toyota Corolla Store" Japanese
dealerships.
</item 25>

<item 26>
Toyota
From September 1947, Toyota's small - sized vehicles were sold under the name ``Toyopet ''(トヨペット). The first vehicle sold under this name was the Toyopet SA,
but it also included vehicles such as the Toyopet SB light truck, Toyopet Stout light truck, Toyopet Crown, Toyopet Master, and the Toyopet Corona. The word``
Toyopet (Japanese article)'' was a nickname given to the Toyota SA due to its small size, as the result of a naming contest the Toyota Company organized in
1947. However, when Toyota eventually entered the American market in 1957 with the Crown, the name was not well received due to connotations of toys and pets.
The name was soon dropped for the American market, but continued in other markets until the mid-1960s.
</item 26>

<item 27>
LMV
LMV (Lidköping Mekaniska Verkstad) was a mechanical workshop in Lidköping, Sweden. They had plans for automobile production and in 1923 a prototype had been
made. The design was by Åke W Eklund. The car was impressive with its low weight (475 kg) and details well suited for the bad Swedish roads of the time. The car
was powered by a French four-cylinder CIMA engine with a Cozette carburettor. The car proved to be reliable, strong and with high acceleration. The plan was to
have various sub-contractors making the parts for the car and then having the parts assembled at the LMV plant. Via SKF Assar Gabrielsson, later founder of
Volvo, had many contacts with LMV, and it is possible that it was from LMV he got the idea to use several subcontractors.
</item 27>

<item 28>
GeminiJets
GeminiJets is a diecast model airplane manufacturer based in Las Vegas, Nevada, United States founded in 1998 under the name of SkyJets. The product line is
named GeminiJets, but ADI (Airliners Distributing Inc.) is the founding company holding the production licenses from airlines and aircraft manufacturers,
including but not limited to Boeing, Airbus, McDonnell Douglas, and Embraer. ADI makes and markets aircraft in several different scales.
</item 28>

<item 29>
Bugatti
Automobiles Ettore Bugatti was a French car manufacturer of high-performance automobiles, founded in 1909 in the then-German city of Molsheim, Alsace by the
Italian-born industrial designer Ettore Bugatti. The cars were known for their design beauty and for their many race victories. Famous Bugattis include the Type
35 Grand Prix cars, the Type 41 "Royale", the Type 57 "Atlantic" and the Type 55 sports car.
</item 29>

<item 30>
Nissan Fuga
The Nissan Fuga (Japanese: 日産・フーガ "Nissan Fūga") is a mid-size luxury sedan produced by Japanese automaker Nissan since October 2004. It is built on a wider,
stretched wheelbase version of the Nissan FM platform. After the Nissan Cima and Nissan President were discontinued in August 2010, the Fuga became Nissan's
flagship vehicle. In North America and Europe, the Fuga is sold as the second and third-generation Infiniti M (Q70 from 2014), where it has been the flagship of
the Infiniti luxury division of Nissan since 2006.
</item 30>

<item 31>
Automeccanica
Automeccanica was a Greek automobile producing company. Founded in 1979, it was one of the companies that produced the "passenger-utility" type of vehicle
popular in Greece at the time for tax categorization reasons. Its creators were former executives of "Autokinitoviomihania Ellados" (meaning 'Greek Car
Industry') a company founded in 1975 to also produce vehicles of this type – it assembled Italian Fissore models based on Fiat products, as well as other Fiat
models and variants. Automeccanica followed a different path, building the "Zebra" model, a passenger-utility car based on the "Daihatsu Charade", as well as
assembling the "Charade" itself. In 1985, when the law favoring the "Zebra"-type vehicles changed, Automeccanica stopped its production (after about 2,000 units
had been built) and started licence production of the Soviet Lada Niva model, while it developed its own cabrio-version of the car.
</item 31>

<item 32>
HPD ARX-03
The HPD ARX-03a, ARX-03b, and ARX-03c are Le Mans Prototypes race cars developed by Honda Performance Development in 2012. The 03a model utilizes a Honda V8
engine for use in the LMP1 category, while the 03b uses a turbocharged V6 engine for the LMP2 category. Three teams have already announced their use of the
ARX-03 in the FIA World Endurance Championship and the American Le Mans Series, as well as at the 24 Hours of Le Mans. Muscle Milk Pickett Racing have purchased
an 03a for use in the American Le Mans Series, joined by two 03bs for Level 5 Motorsports. In the FIA World Endurance Championship, Strakka Racing and JRM
Racing will campaign a single 03a each, joined by a single-car 03b entry by Starworks Motorsport in LMP2.
</item 32>

<item 33>
Infiniti Kuraza
The Infiniti Kuraza is a concept car designed by Nissan, under the Infiniti brand at the Nissan Technical Center in Atsugi, Japan, headed by product design
director Kojii Nagano. It made its world debut in Detroit, at the 2005 North American International Auto Show. The Infiniti Kuraza ultimately never made it to
production.
</item 33>

<item 34>
Louis Delâge
Born Pierre Louis Delâge to a family of modest means in Cognac in the Charente "département" of France, as an infant he lost the sight in one eye. At the age of
sixteen, he went to study at a trade school Arts et Métiers ParisTech in the city of Angers, graduating with an engineering degree in 1893. Delage then
fulfilled his military obligation and was stationed in Algeria. Discharged in 1895, he found work with a railway company in the south of France but in 1900
moved to Paris. There, he was employed in the engineering and design department of a motor vehicle manufacturing concern until 1903 when he received an offer to
join the fledgling Renault automobile company.
</item 34>

<item 35>
Datsun Type 12
The 1933 Datsun Type 12 was a small car produced by the Nissan corporation. The name Datsun was used by DAT for their line of small cars. After the DAT
corporation was absorbed into Nissan, these cars continued to be produced, and the original model name was maintained. The Type 12 was basically similar to the
earlier 1932 Type 11, but had a larger engine.
</item 35>

<item 36>
Aero A.12
The Aero A.12 was a Czechoslovakian biplane light bomber and military reconnaissance aircraft manufactured in small numbers shortly after World War I. Although
reminiscent of the Hansa-Brandenburg-designed aircraft that Aero was building during the war under licence as the Ae.10, the A.12 was the company's own design.
It is perhaps most significant as the direct descendant of the highly successful A.11 and its various derivatives. An example of the type is preserved at the
Letecké Muzeum in Kbely.
</item 36>

<item 37>
Datsun Sports
The Datsun Sports (called Datsun Fairlady in the Japanese and Australian markets), was a series of roadsters produced by Nissan in the 1960s. The series was a
predecessor to the Z-car in the Fairlady line, and offered a competitor to the European MG, Triumph, Fiat and Alfa Romeo sports cars. The line began with the
1959 S211 and continued through 1970 with the SP311 and SR311 lines.
</item 37>

<item 38>
Nissan Rogue
Nissan Rogue 2014 S AWD Overview Production 2013 -- present Assembly Smyrna, Tennessee, United States (Nissan USA) Designer Keisuke Otsuki Body and chassis
Platform Nissan CMF platform (CMF - CD) Related Nissan Rogue Nissan Qashqai Renault Koleos Powertrain Engine Petrol 2.0 L MR20DD 143 hp (106 kW) I4 (144 hp for
X-Trail Hybrid) 2.5 L QR25DE 170 hp (126 kW) I4 Diesel 2.0 L 177 bhp (130kW) I4) 1.6 L Y9M 130 bhp (96 kW) I4 Transmission 6 - speed manual 6 - speed automatic
CVT Dimensions Wheelbase 2,705 mm (106.5 in) Length 4,641 mm (182.7 in) Width 1,820 mm (71.65 in) Height 1,709 mm (67.3 in) Chronology Predecessor Nissan
Qashqai + 2 (7 passenger models only)
</item 38>

<item 39>
TEMSA
TEMSA Global is a coach, bus and light truck manufacturer located in Adana, Turkey. The company is part of the Sabancı Group, a large Turkish industrial and
commercial conglomerate. TEMSA is a member of the Turkish Automotive Manufacturers Association. Temsa's Adana plant has an annual production capacity of 11,500
vehicles; 4,000 buses and coaches and 7,500 light trucks.
</item 39>

<item 40>
Toyopet Master
The Toyopet Master, introduced in January 1955, is a passenger car that was an update to the SF/RH model with a modernized body. As for its predecessor, it has
a ladder frame with leaf sprung front and rear axles. The Toyopet Master was an evolution of an earlier Toyota sedan called the Toyota SF/RH model (also known
as the Super), and was sold in parallel with the first Toyota Crown. The more conservative Master was introduced as a frugally equipped version meant for taxi
usage. The Master and Crown shared the same R-series engine, which produces in the Master. It was sold at a chain of Toyota Japan dealerships called "Toyota
Store", next to the more upscale Crown, which was intended as a private purchase alternative to the Master.
</item 40>

<item 41>
Datsun DC-3
The Datsun DC-3 was a lightweight automobile produced by Nissan and sold under the Datsun brand in 1952. The series was a predecessor to the Fairlady sports
cars, and succeeded the pre-war Road Star. It was powered by the 860 cc Nissan D10 straight-four engine which produced and could propel the DC-3 to . The side
badges read "Datsun 20" ("20" meaning 20PS). Leaf springs were used in the suspension, and a three-speed manual transmission was specified. Four people could
ride in the DC-3. Only 50 DC-3s were ever built; of these, 30 were sold (the remaining cars were converted back into trucks). A variant of the DC-3 was the
Datsun 5147 pickup.
</item 41>

<item 42>
Mercedes-Benz T2
The Mercedes-Benz T2 was a transporter manufactured by Daimler-Benz. The T2 is also known as the "Düsseldorf transporter", since it was built in Düsseldorf from
1967 on. The third series, built from 1996 at Ludwigsfelde, was branded the Mercedes-Benz Vario. Some T2s were assembled by Mercedes-Benz España in their
Alcobendas assembly plant.
</item 42>

<item 43>
Daihatsu Charmant
The Daihatsu Charmant is a subcompact sedan built by Daihatsu of Japan, based on the Toyota Corolla. It was replaced by the Daihatsu Applause. The Charmant was
originally a spin-off of the Toyota Corolla of the 1970s; model changes paralleled those of the Corolla. All Charmants were fitted with Toyota inline-four
engines, ranging from 1.2 to 1.6 litres. The word "charmant" is French for charming.
</item 43>

<item 44>
Hatz
Founded in 1880 by Mathias Hatz, the company began to build engines in 1904. In 1910, Hatz began to produce hot bulb engines for stationary use. Based on that
engine, the first Hatz water-cooled diesel engine, the H-series, was developed (max. power: 6 kW; engine speed: 500 rpm; weight: 430 kg). Three years later, a
new plant was built at the present location and Hatz started to export engines to South America. In 1936, a two stroke engine with horizontal cylinder layout,
the L2, which was especially intended for the use by the construction industry (max. power: 8 kW; engine speed: 1100 rpm; weight: 360 kg) was developed.
</item 44>

<item 45>
Delage
Delage was a French luxury automobile and racecar company founded in 1905 by Louis Delage in Levallois-Perret near Paris; it was acquired by Delahaye in 1935
and ceased operation in 1953.
</item 45>

<item 46>
Hyundai Trago
The Hyundai Trago (hangul:현대 트라고) is a line of heavy-duty commercial vehicle by Hyundai Motor Company in luxury commercial vehicle. The range was primarily
available as luxury cargo and dump truck, tractor. Its model truck name is 'Hyundai', but in USA and Canada it was known as Bering HD or Bering HDMX, and Korea
truck based it was known as Hyundai New Power Truck.
</item 46>

<item 47>
Datsun
Datsun (, ) is an automobile brand owned by Nissan. Datsun's original production run began in 1931. From 1958 to 1986, only vehicles exported by Nissan were
identified as Datsun. By 1986 Nissan had phased out the Datsun name, but re-launched it in June 2013 as the brand for low-cost vehicles manufactured for
emerging markets.
</item 47>

<item 48>
Kawasaki MULE
Kawasaki MULE Kawasaki MULE 3010 Diesel Overview Manufacturer Kawasaki Heavy Industries Motorcycle & Engine Production 1988 -- present Body and chassis Class
UTV Body style Open cab utility vehicle
</item 48>

<item 49>
Infiniti Q45
The Infiniti Q45 is a full-size luxury car which was sold by Nissan's Infiniti brand from 1989 until 2006. It is a rear wheel drive, four-door sedan powered by
a V8 engine. Early generations were based on the automaker's Japanese-market flagship sedan, the Nissan President, while models produced after 1996 were based
on the slightly smaller Nissan Cima. Exports of the Q45 ceased after 2006, but the Cima continued to be sold in Japan until August 2010, when production of both
the Cima and President ended.
</item 49>

<item 50>
Nissan Actic
The Nissan Actic was a concept car design study by Nissan Design America in La Jolla, California, and presented at the 2004 North American International Auto
Show. The vehicle itself is a crossover SUV style, with smooth, bullet-shaped bodywork that looks vaguely like a small Nissan Murano.
</item 50>
=== END ITEM id=22945f44e3bec8a9 ===

=== ITEM id=29a5d99c27ecd6e8 ===
Gold sentences and facts:
Sentence 0: Mauro Scocco (born 11 September 1962) is a Swedish pop artist of Italian descent. He has been described as "one of the sharpest songwriters in Sweden". Scocco was the singer for the pop group Ratata (1980–83) transformed into a duo with Johan Ekelund (1983–89). After Ratata, Scocco has continued as a solo artist since. In 2014, he cooperated with Plura Jonsson releasing a joint album as "Mauro & Plura".
  Fact 0.0: Mauro Scocco was born on 11 September 1962.
  Fact 0.1: Mauro Scocco is a Swedish pop artist.
  Fact 0.2: Mauro Scocco is of Italian descent.
  Fact 0.3: Mauro Scocco has been described as 'one of the sharpest songwriters in Sweden'.
  Fact 0.4: Mauro Scocco was the singer for the pop group Ratata (1980–83).
  Fact 0.5: Ratata was transformed into a duo with Johan Ekelund (1983–89).
  Fact 0.6: After Ratata, Mauro Scocco has continued as a solo artist since.
  Fact 0.7: In 2014, Mauro Scocco cooperated with Plura Jonsson, releasing a joint album as 'Mauro & Plura'.
Sentence 1: "Sarah" is a song written and recorded by Mauro Scocco on the 1988 album "Mauro Scocco". The song charted at Svensktoppen for 14 veckor weeks between 7 October 1988-22 January 1989, topping the chart. The single was released in 1988, and topped the Swedish singles chart. Sarah also became the most popular Trackslistan song of 1988.
  Fact 1.0: 'Sarah' is a song written and recorded by Mauro Scocco on the 1988 album 'Mauro Scocco'.
  Fact 1.1: 'Sarah' charted at Svensktoppen for 14 weeks.
  Fact 1.2: 'Sarah' charted at Svensktoppen between 7 October 1988 and 22 January 1989.
  Fact 1.3: 'Sarah' topped the Svensktoppen chart.
  Fact 1.4: The single 'Sarah' was released in 1988.
  Fact 1.5: The single 'Sarah' topped the Swedish singles chart.
  Fact 1.6: 'Sarah' was the most popular Trackslistan song of 1988.

Retrieved items:
<item 1>
Jay Johnston
Jay Johnston (born October 22, 1968) is an American actor and comedian best known for his work as a writer and cast member on the HBO sketch comedy series "Mr.
Show" and for playing the role of Officer Jay McPherson on "The Sarah Silverman Program".
</item 1>

<item 2>
Maya Pedersen-Bieri
Maya Pedersen-Bieri (born 27 November 1972 in Spiez) is a Swiss-Norwegian skeleton racer who has competed since 1995. She won the gold medal in the women's
skeleton event at the 2006 Winter Olympics in Turin. She retired from the sport in 2010 before returning to compete for Norway (the country of her husband and
coach, Snorre Pedersen) in 2016, becoming at the oldest woman to start a World Cup race when she returned to the top level of skeleton in 2017. She is listed in
the International Bobsleigh and Skeleton Federation athlete registration system as Maya Pedersen.
</item 2>

<item 3>
Sarah (Mauro Scocco song)
"Sarah" is a song written and recorded by Mauro Scocco on the 1988 album "Mauro Scocco". The song charted at Svensktoppen for 14 veckor weeks between 7 October
1988-22 January 1989, topping the chart. The single was released in 1988, and topped the Swedish singles chart. Sarah also became the most popular Trackslistan
song of 1988.
</item 3>

<item 4>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 4>

<item 5>
Sarah Stewart (author)
Sarah Stewart (born 1939) is an American author of children's books. She is married to David Small and lives in a manor house in Mendon, Michigan.
</item 5>

<item 6>
Sarah McLeod
Sarah McLeod (born 18 July 1971) is a New Zealand film and television actress. Her most notable role was in the Peter Jackson films The Lord of the Rings: The
Fellowship of the Ring and The Lord of the Rings: The Return of the King as Rosie Cotton, a female hobbit who marries Samwise Gamgee. Her daughter Maisy played
Rosie and Sam's baby. McLeod also co-starred in the New Zealand soap opera Shortland Street as Cindy Watson from 2008 to 2009.
</item 6>

<item 7>
William Shakespeare
William Shakespeare was the son of John Shakespeare, an alderman and a successful glover (glove-maker) originally from Snitterfield, and Mary Arden, the
daughter of an affluent landowning farmer. He was born in Stratford-upon-Avon and baptised there on 26 April 1564. His actual date of birth remains unknown, but
is traditionally observed on 23 April, Saint George's Day. This date, which can be traced to a mistake made by an 18th-century scholar, has proved appealing to
biographers because Shakespeare died on the same date in 1616. He was the third of eight children, and the eldest surviving son.
</item 7>

<item 8>
Anna Claypoole Peale
Anna Claypoole Peale was born on March 6, 1791, in Philadelphia, Pennsylvania, to James Peale (1749–1831) and Mary Chambers Claypoole Peale (1753–1829). Anna
was the fourth of six children, and the third daughter. Her siblings were: Jane Ramsay (1785–1834), Maria (1787–1866), James Jr. (1789–1876), Margaretta
Angelica (1795–1882), Sarah Miriam (Sally) (1800–1885) and Eleanor. Anna was the only child to carry the Claypoole name, and used it throughout her career.
</item 8>

<item 9>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 9>

<item 10>
Erin Pitt
Pitt was born in Hamilton, Ontario, one of six siblings. She has two sisters and three brothers. She has attended the Hamilton Academy of Performing Arts, where
she studies acting, singing and dancing, and has performed with the Hamilton City Ballet.
</item 10>

<item 11>
Madison James
Madison James Days of our Lives character Portrayed by Sarah Joy Brown Duration 2011 -- 12 First appearance October 4, 2011 (2011 - 10 - 04) Last appearance
August 15, 2012 (2012 - 08 - 15) Created by Marlene Clark Poulter and Darrell Ray Thomas, Jr. Introduced by Ken Corday, Noel Maxam and Greg Meng Classification
Former, regular Profile Other names Madison McEntyre Occupation CEO of Mad World Cosmetics Residence Deceased show Family Siblings Becky (sister) Spouse Ian
McAllister
</item 11>

<item 12>
Sarah
Sarah or Sara is a matriarch in the Hebrew Bible, who is the wife of Abraham and the mother of Isaac. She is described once as Abraham's sister, and another
time as his half -- sister, each in a context where Abraham is dealing with a ruler whom Abraham fears will take her.
</item 12>

<item 13>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 13>

<item 14>
Jennifer Higdon
Jennifer Higdon (born December 31, 1962) is an American composer of classical music and composition teacher. She has received many awards including the 2010
Pulitzer Prize in Music for her Violin Concerto and a 2009 Grammy Award for Best Contemporary Classical Composition for her Percussion Concerto.
</item 14>

<item 15>
Sarah Osborne
All three women were considered social outcasts, albeit for different reasons. Tituba was an enslaved woman for Samuel Parris and his family; she and Sarah Good
were both poor women, whereas Osborne was not. Osborne had not attended church in almost three years due to a long illness, and was still dealing with legal
issues with the Putnam family. The accusations against Osborne likely were the product of powerful suggestions from the Putnam family. The warrant for Sarah
Osborne's arrest was written for March 1, 1692. She was to be placed in the Boston jails for the duration of her examinations and trials and was sent to Boston
along with Tituba and Sarah Good on March 7th, 1692. During her examinations, she claimed she was innocent and denied being involved with evil spirits or
hurting the children. She did not confess, nor did she accuse anyone else. This contrasts Tituba's account, who confessed to witchcraft and claimed that Osborne
and Sarah Good participated in witchcraft with her. Osborne died in jail on May 10, 1692, believed to have been 49 years of age.
</item 15>

<item 16>
Roza Eskenazi
Eskenazi was born Sarah Skinazi to an impoverished Sephardic Jewish family in Istanbul, in the Constantinople Vilayet of the Ottoman Empire. Throughout her
career she hid her real date of birth, and claimed to have been born in 1910. In fact, she was at least a decade older, and was likely born sometime between
1895 and 1897. Her father, Avram Skinazi, was a rag dealer. In addition to Roza, he and his wife Flora had two sons, Nisim, the eldest, and Sami.
</item 16>

<item 17>
Sarah Burney
Sarah Harriet Burney (29 August 1772 – 8 February 1844) was an English novelist, the daughter of musicologist and composer Charles Burney, and half-sister of
the novelist and diarist Frances Burney (Madame d'Arblay). She had some intermittent success with her novels.
</item 17>

<item 18>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 18>

<item 19>
The Incredible Sarah
The Incredible Sarah is a 1976 British drama film directed by Richard Fleischer and starring Glenda Jackson. It presents a dramatization of the acting career of
Sarah Bernhardt.
</item 19>

<item 20>
Lesley Joseph
Lesley Diana Joseph (born 14 October 1945) is an English actress and broadcaster, known for playing Dorien Green in the television sitcom Birds of a Feather
from 1989 to 1998, and again since 2014. Other television credits include Absurd Person Singular (1985) and Night and Day (2001 -- 03). Her stage roles include
UK touring productions of Thoroughly Modern Millie (2005), Calendar Girls (2011) and Annie (2015). In 2018, she was nominated for the Olivier Award for Best
Supporting Actress in a Musical, for the original West End production of Young Frankenstein.
</item 20>
=== END ITEM id=29a5d99c27ecd6e8 ===

=== ITEM id=631e38805464dd45 ===
Gold sentences and facts:
Sentence 0: Marcinkus is a one-man play, by American author Tom Flannery based on the life of Roman Catholic Archbishop Paul Marcinkus.
  Fact 0.0: Marcinkus is a one-man play.
  Fact 0.1: Marcinkus is by American author Tom Flannery.
  Fact 0.2: Marcinkus is based on the life of Roman Catholic Archbishop Paul Marcinkus.
Sentence 1: Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of the most gifted songwriters to emerge at the turn of the century."
  Fact 1.0: Tom Flannery was born on July 12, 1966.
  Fact 1.1: Tom Flannery is an American singer-songwriter.
  Fact 1.2: Tom Flannery is a playwright.
  Fact 1.3: Tom Flannery is from Scranton, Pennsylvania, United States.
  Fact 1.4: AllMusic has called Tom Flannery "one of the most gifted songwriters to emerge at the turn of the century."

Retrieved items:
<item 1>
Marc Aryan
Henri Markarian, better known as Marc Aryan (14 November 1926 in Valence, France – 30 November 1985 in Ohain, Belgium), was a French-Belgian singer, songwriter,
and record producer of Armenian descent born as a French citizen, who also acquired Belgian citizenship after a long residency in the country.
</item 1>

<item 2>
Marc H. Ellis
Marc H. Ellis (born 1952) is an American author, liberation theologian, and a retired University Professor of Jewish Studies, Professor of History and Director
of the Center for Jewish Studies at Baylor University. He is currently visiting professor of several international universities, including the University of
Innsbruck, Austria and the United Nations University for Peace, Costa Rica.
</item 2>

<item 3>
Mark Fradkin
Mark Grigoryevich Fradkin (Марк Григорьевич Фрадкин, May 4, 1914 in Vitebsk, Russian Empire, now Belarus – April 4, 1990 in Moscow, USSR) was a Soviet composer,
author of numerous popular songs (many of which were co-written with poet Yevgeny Dolmatovsky) and musical scores for forty films. In 1979, Mark Fradkin
received the USSR State Prize and, in 1985, he was granted the status of the People’s Artist of the USSR.
</item 3>

<item 4>
Zoltán Huszárik
Huszárik was born in the small village of Domony, Hungary. His father died when he was two years old. Being an only child, Huszárik had an adoring relationship
with his widowed mother. His background had a great influence on his work.
</item 4>

<item 5>
Marcinkus
Marcinkus is a one-man play, by American author Tom Flannery based on the life of Roman Catholic Archbishop Paul Marcinkus.
</item 5>

<item 6>
Matej Sternen
Sternen was born in Verd, now part of the Carniolan municipality of Vrhnika, then part of the Austro-Hungarian Empire. He attended the secondary school in Krško
and attended technical school in Graz between 1888 and 1891. After finishing the school in Graz, he enrolled at the Academy of Fine Arts in Vienna. In 1897 he
left Vienna for Munich, where he studied at Anton Ažbe's private art school. He lived and worked in the Bavarian capital until Ažbe's death in 1905.
</item 6>

<item 7>
Inky Mark
Inky Mark (; born November 17, 1947) is a Canadian politician and a former member of the House of Commons of Canada, representing the Manitoba riding of
Dauphin—Swan River—Marquette. Mark was a member of the Conservative Party of Canada, although he frequently criticized and took positions opposite the party and
its leader, Stephen Harper. Mark ran in the 2015 federal election, noting that he is now a Green Party of Canada member but that he would still run as an
independent. He lost significantly.
</item 7>

<item 8>
David Markson
David Merrill Markson (December 20, 1927 – c. June 4, 2010) was an American novelist. He was the author of several postmodern novels, including "Springer's
Progress", "Wittgenstein's Mistress", and "Reader's Block". His final book, "The Last Novel", published in 2007, was called "a real tour de force" by "The New
York Times".
</item 8>

<item 9>
Frank Kubatzki
Frank Kubatzki (May 12, 1877 – ?) was an American blacksmith from Milwaukee who served three terms as a Democratic member of the Wisconsin State Assembly
representing the 8th Milwaukee County District (8th Ward of the City of Milwaukee).
</item 9>

<item 10>
Mark Starowicz
Born in Worksop, England, the son of Polish émigrés, he and his family immigrated to Montreal in 1954. He attended Loyola High School and received a B.A. from
McGill University in 1968. In 1964, he started as a reporter for the "Montreal Gazette". He moved to the "McGill Daily" in 1968 and to the "Toronto Star" in
1969.
</item 10>
=== END ITEM id=631e38805464dd45 ===

=== ITEM id=83b3ee649f387c3e ===
Gold sentences and facts:
Sentence 0: The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the North American version of the KA9 series Honda Legend.
  Fact 0.0: The Acura Legend is a mid-size luxury/executive car manufactured by Honda
  Fact 0.1: The Acura Legend was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura
  Fact 0.2: The Acura Legend was sold from 1985 to 1995
  Fact 0.3: The Acura Legend was sold as a sedan, which was classified as a full-size car
  Fact 0.4: The Acura Legend was sold as a coupe, which was classified as a mid-size car
  Fact 0.5: The coupe's classification is similar to how the Honda Accord is set up today
  Fact 0.6: The Acura Legend was the first flagship sedan sold under the Acura nameplate
  Fact 0.7: The Acura Legend was renamed in 1996 as the Acura 3.5RL
  Fact 0.8: The Acura 3.5RL was the North American version of the KA9 series Honda Legend
Sentence 1: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 1.0: Some buyers lamented the small size of the first Japanese compacts
  Fact 1.1: Toyota and Nissan (then known as Datsun) introduced larger cars
  Fact 1.2: The larger cars introduced by Toyota and Nissan included the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810
  Fact 1.3: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and power windows and central locking
  Fact 1.4: The larger cars added these amenities without increasing the price of the vehicle
  Fact 1.5: A decade after the 1973 oil crisis, Honda, Toyota and Nissan opened US assembly plants
  Fact 1.6: Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints when they opened US assembly plants
  Fact 1.7: Honda, Toyota and Nissan established luxury divisions (Acura, Lexus and Infiniti, respectively)
  Fact 1.8: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands
Sentence 2: Watanabe, who earned a degree in economics from Tokyo's Keio University, joined Toyota upon graduating from that university in 1964.
  Fact 2.0: Watanabe earned a degree in economics from Tokyo's Keio University
  Fact 2.1: Watanabe joined Toyota upon graduating from Keio University in 1964

Retrieved items:
<item 1>
Acura Legend
The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand,
Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the
Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the
North American version of the KA9 series Honda Legend.
</item 1>

<item 2>
Toyota Automobile Museum
The is a large museum showcasing Toyota's storied past. It is a large complex located in Nagakute city, a city close to Nagoya, Japan.
</item 2>

<item 3>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 3>

<item 4>
Janesville Assembly Plant
Janesville Assembly Plant is a former automobile factory owned by General Motors located in Janesville, Wisconsin. Opened in 1919, it was the oldest operating
GM plant when it was largely idled in December 2008, and ceased all remaining production on April 23, 2009. The demolition of the plant began in April 2018.
</item 4>

<item 5>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 5>

<item 6>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 6>

<item 7>
Katsuaki Watanabe
Watanabe, who earned a degree in economics from Tokyo's Keio University, joined Toyota upon graduating from that university in 1964.
</item 7>

<item 8>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 8>

<item 9>
Ford Motor Company Assembly Plant
The Ford Richmond Plant, formally the Ford Motor Company Assembly Plant, in Richmond, California, was the largest assembly plant to be built on the West Coast
and its conversion to wartime production during World War II aided the United States' war effort. The plant is part of the Rosie the Riveter/World War II Home
Front National Historical Park and is listed on the National Register of Historic Places. It currently houses the National Park Service visitor center, several
private businesses and the Craneway Pavilion, an event venue.
</item 9>

<item 10>
Automotive industry
Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5
Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France
3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China
1,715,871
</item 10>
=== END ITEM id=83b3ee649f387c3e ===

=== ITEM id=a200f2fc783b4dd9 ===
Gold sentences and facts:
Sentence 0: Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
  Fact 0.0: Bon 'John' Phan was born on October 10, 1974 in Da Nang, Vietnam.
  Fact 0.1: Bon 'John' Phan is a Vietnamese-American professional poker player.
  Fact 0.2: Bon 'John' Phan is based in Stockton, California.
  Fact 0.3: Bon 'John' Phan is a two-time World Series of Poker bracelet winner.
  Fact 0.4: Bon 'John' Phan is a winner of the World Poker Tour Championships.
  Fact 0.5: Bon 'John' Phan is a four-time final tablist of the World Poker Tour Championships.
Sentence 1: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 1.0: South Central Coast is one of the regions of Vietnam.
  Fact 1.1: South Central Coast consists of the independent municipality of Da Nang and seven other provinces.
  Fact 1.2: The southern provinces Ninh Thuan and Binh Thuan are sometimes seen as part of the Southeast region.
  Fact 1.3: The Paracel Islands (Hoang Sa District) are part of the South Central Coast region.
  Fact 1.4: The Spratly Islands (Truong Sa District) are part of the South Central Coast region.
Sentence 2: The Cái River () is a river of Vietnam. It flows through Khánh Hòa Province and Đắk Lắk Province. The river has a basin area of 1904 km².
  Fact 2.0: The Cai River is a river of Vietnam.
  Fact 2.1: The Cai River flows through Khanh Hoa Province.
  Fact 2.2: The Cai River flows through Dak Lak Province.
  Fact 2.3: The Cai River has a basin area of 1904 square kilometres.

Retrieved items:
<item 1>
Mueang Phan
Mueang Phan () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 19,326 people.
The "tambon" contains 25 villages.
</item 1>

<item 2>
Thới Bình District
Thới Bình is a rural district of Cà Mau Province in the Mekong Delta region of Vietnam. As of 2003 the district had a population of 138,763. The district covers
an area of 631 km². The district capital lies at Thới Bình. Thới Bình borders U Minh District to the west, Kiên Giang Province to the north, Bạc Liêu Province
to the east and northeast, and Cà Mau to the south.
</item 2>

<item 3>
John Phan
Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time
World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
</item 3>

<item 4>
An Phú District
An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into
Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
</item 4>

<item 5>
Cái River
The Cái River () is a river of Vietnam. It flows through Khánh Hòa Province and Đắk Lắk Province. The river has a basin area of 1904 km².
</item 5>

<item 6>
Mount Cẩn
núi Cẩn is a mountain of the Xuân Sơn National Park in Phú Thọ Province in northern Vietnam. It is the third highest point in the park at 1144 metres. The Park
also contains núi Voi and núi Ten.
</item 6>

<item 7>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 7>

<item 8>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 8>

<item 9>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 9>

<item 10>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 10>
=== END ITEM id=a200f2fc783b4dd9 ===
