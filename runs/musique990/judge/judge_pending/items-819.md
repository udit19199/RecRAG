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

=== ITEM id=5c837d803dcf6a61 ===
Gold sentences and facts:
Sentence 0: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 0.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 0.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 0.2: Thailand had automatically qualified for the final tournament.
Sentence 1: Under British administration, Myanmar was the second-wealthiest country in South-East Asia. It had been the world's largest exporter of rice. Myanmar also had a wealth of natural and labour resources. British Burma began exporting crude oil in 1853, making it one of the earliest petroleum producers in the world. It produced 75% of the world's teak and had a highly literate population. The wealth was however, mainly concentrated in the hands of Europeans. In 1930s, agricultural production fell dramatically as international rice prices declined, and did not recover for several decades.
  Fact 1.0: Under British administration, Myanmar was the second-wealthiest country in South-East Asia.
  Fact 1.1: Myanmar had been the world's largest exporter of rice.
  Fact 1.2: Myanmar had a wealth of natural and labour resources.
  Fact 1.3: British Burma began exporting crude oil in 1853.
  Fact 1.4: British Burma was one of the earliest petroleum producers in the world.
  Fact 1.5: British Burma produced 75% of the world's teak.
  Fact 1.6: British Burma had a highly literate population.
  Fact 1.7: The wealth of British Burma was mainly concentrated in the hands of Europeans.
  Fact 1.8: In the 1930s, agricultural production in Myanmar fell dramatically as international rice prices declined.
  Fact 1.9: Agricultural production in Myanmar did not recover for several decades.
Sentence 2: A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
  Fact 2.0: A Don is a village in south-eastern Laos near the border with Vietnam.
  Fact 2.1: A Don is located in Kaleum District in Sekong Province.
Sentence 3: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 3.0: Myanmar, also known as Burma, is the northwestern-most country of mainland Southeast Asia.
  Fact 3.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 3.2: Myanmar lies along the Indian and Eurasian Plates, to the southeast of the Himalayas.
  Fact 3.3: The Bay of Bengal is to the west of Myanmar.
  Fact 3.4: The Andaman Sea is to the south of Myanmar.
  Fact 3.5: Myanmar is strategically located near major Indian Ocean shipping lanes.

Retrieved items:
<item 1>
Big Wood and Little Wood
Big Wood and Little Wood are two patches of woodland in Hampstead Garden Suburb in the London Borough of Barnet. They are a Site of Borough Importance for
Nature Conservation, Grade 1, and a Local Nature Reserve. Big Wood is 7.3 hectares and Little Wood is 1.2 hectares.
</item 1>

<item 2>
British Togoland
Following the Second World War, the political status of British Togoland changed – it became a United Nations Trust Territory, although still administered by
the United Kingdom. During the decolonization of Africa, a plebiscite was organised in British Togoland in May 1956 to decide the future of the territory. A
majority of voters taking part voted to merge the territory with the neighbouring Gold Coast, a British Crown colony.
</item 2>

<item 3>
2020 AFC U-23 Championship qualification
Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification
despite having automatically qualified for the final tournament.
</item 3>

<item 4>
British Empire
The pro-decolonisation Labour government, elected at the 1945 general election and led by Clement Attlee, moved quickly to tackle the most pressing issue facing
the empire: that of Indian independence. India's two major political parties—the Indian National Congress and the Muslim League—had been campaigning for
independence for decades, but disagreed as to how it should be implemented. Congress favoured a unified secular Indian state, whereas the League, fearing
domination by the Hindu majority, desired a separate Islamic state for Muslim-majority regions. Increasing civil unrest and the mutiny of the Royal Indian Navy
during 1946 led Attlee to promise independence no later than 1948. When the urgency of the situation and risk of civil war became apparent, the newly appointed
(and last) Viceroy, Lord Mountbatten, hastily brought forward the date to 15 August 1947. The borders drawn by the British to broadly partition India into Hindu
and Muslim areas left tens of millions as minorities in the newly independent states of India and Pakistan. Millions of Muslims subsequently crossed from India
to Pakistan and Hindus vice versa, and violence between the two communities cost hundreds of thousands of lives.
</item 4>

<item 5>
Myanmar
Under British administration, Myanmar was the second-wealthiest country in South-East Asia. It had been the world's largest exporter of rice. Myanmar also had a
wealth of natural and labour resources. British Burma began exporting crude oil in 1853, making it one of the earliest petroleum producers in the world. It
produced 75% of the world's teak and had a highly literate population. The wealth was however, mainly concentrated in the hands of Europeans. In 1930s,
agricultural production fell dramatically as international rice prices declined, and did not recover for several decades.
</item 5>

<item 6>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 6>

<item 7>
British Raj
The British Raj (/ rɑːdʒ /; from rāj, literally, ``rule ''in Hindustani) was the rule by the British Crown in the Indian subcontinent between 1858 and 1947. The
rule is also called Crown rule in India, or direct rule in India. The region under British control was commonly called British India or simply India in
contemporaneous usage, and included areas directly administered by the United Kingdom, which were collectively called British India, and those ruled by
indigenous rulers, but under British tutelage or paramountcy, and called the princely states. The de facto political amalgamation was also called the Indian
Empire and after 1876 issued passports under that name. As India, it was a founding member of the League of Nations, a participating nation in the Summer
Olympics in 1900, 1920, 1928, 1932, and 1936, and a founding member of the United Nations in San Francisco in 1945.
</item 7>

<item 8>
Partition of India
"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the
chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West
Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
</item 8>

<item 9>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 9>

<item 10>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 10>
=== END ITEM id=5c837d803dcf6a61 ===

=== ITEM id=b49d06dc56b4ec71 ===
Gold sentences and facts:
Sentence 0: The Black Saint and the Sinner Lady is a studio album by American jazz musician Charles Mingus, released on Impulse! Records in 1963. The album consists of a single continuous composition—partially written as a ballet—divided into four tracks and six movements.
  Fact 0.0: The Black Saint and the Sinner Lady is a studio album by American jazz musician Charles Mingus.
  Fact 0.1: The Black Saint and the Sinner Lady was released on Impulse! Records in 1963.
  Fact 0.2: The album consists of a single continuous composition.
  Fact 0.3: The composition was partially written as a ballet.
  Fact 0.4: The composition is divided into four tracks and six movements.
Sentence 1: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 1.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 1.1: The race was held on Saturday night under the lights.
  Fact 1.2: Phoenix is long considered a popular Indy car track.
  Fact 1.3: Phoenix has a rich history of open wheel races.
  Fact 1.4: Phoenix's open wheel history includes a spectacular crash involving Johnny Rutherford (1980).
  Fact 1.5: Phoenix's open wheel history includes the final career victory for Indy legend Mario Andretti (1993).
Sentence 2: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 2.0: Charles Mingus was born in Nogales, Arizona.
  Fact 2.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 2.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 2.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 2.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 2.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 2.6: By most accounts, the family's founding patriarch was a German immigrant.
  Fact 2.7: Charles Mingus's ancestors included German American, African American, and Native American people.
Sentence 3: Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi (97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
  Fact 3.0: Tucson is a city and the county seat of Pima County, Arizona, United States.
  Fact 3.1: Tucson is home to the University of Arizona.
  Fact 3.2: The 2010 United States Census put Tucson's population at 520,116.
  Fact 3.3: The 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544.
  Fact 3.4: The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA).
  Fact 3.5: The Tucson-Nogales CSA had a total population of 980,263 as of the 2010 Census.
  Fact 3.6: Tucson is the second-largest populated city in Arizona, behind Phoenix.
  Fact 3.7: Tucson and Phoenix both anchor the Arizona Sun Corridor.
  Fact 3.8: Tucson is located 108 miles (174 km) southeast of Phoenix.
  Fact 3.9: Tucson is located 60 mi (97 km) north of the U.S.-Mexico border.
  Fact 3.10: Tucson is the 33rd largest city in the United States.
  Fact 3.11: Tucson is the 59th largest metropolitan area in the United States.
  Fact 3.12: Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems.
  Fact 3.13: Tucson is nicknamed Optics Valley.

Retrieved items:
<item 1>
Race with the Devil
Race with the Devil is a 1975 American action horror film directed by Jack Starrett, written by Wes Bishop and Lee Frost, and starring Peter Fonda, Warren
Oates, Loretta Swit, and Lara Parker. This was the second of three films Fonda and Oates would star in together ("The Hired Hand" (1971) was their first, and
"92 in the Shade" (1975) was their third). "Race with the Devil" is a hybrid of the horror, action, and car chase genres.
</item 1>

<item 2>
Jeff Altenburg
Jeff Altenburg is a professional race car driver born in the USA. He has won sixteen national championships in both amateur and professional racing.
</item 2>

<item 3>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 3>

<item 4>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 4>

<item 5>
The Black Saint and the Sinner Lady
The Black Saint and the Sinner Lady is a studio album by American jazz musician Charles Mingus, released on Impulse! Records in 1963. The album consists of a
single continuous composition—partially written as a ballet—divided into four tracks and six movements.
</item 5>

<item 6>
Indiana
Indiana  (listen) is a U.S. state in the Midwestern and Great Lakes regions of North America. Indiana is the 38th-largest by area and the 17th-most populous of
the 50 United States. Its capital and largest city is Indianapolis. Indiana was admitted to the United States as the 19th U.S. state on December 11, 1816.
Indiana borders Lake Michigan to the northwest, Michigan to the north, Ohio to the east, Kentucky to the south and southeast, and Illinois to the west.
</item 6>

<item 7>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 7>

<item 8>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 8>

<item 9>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 9>

<item 10>
1967 Italian Grand Prix
This race is considered one of Jim Clark's greatest performances in Formula One. He led the race until lap 12 when he picked up a puncture and lost an entire
lap. He then spent the next 48 laps recovering through the field, taking the lead on lap 60, and pulled away. But on the final lap, a faulty fuel pump allowed
Jack Brabham and Surtees to pass the Scotsman and finish first and second, with Surtees ahead by less than a car length at the line. This was the second victory
for the Honda F1 team, and the last for the factory team until Jenson Button won the 2006 Hungarian Grand Prix. Some fans and journalists still consider this
race to be, in terms of race action and excitement, the greatest Grand Prix of all time.
</item 10>
=== END ITEM id=b49d06dc56b4ec71 ===

=== ITEM id=c21f25f85fa22945 ===
Gold sentences and facts:
Sentence 0: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 0.0: The Right Stuff Records is a reissue record label.
  Fact 0.1: The Right Stuff Records was part of EMI.
  Fact 0.2: EMI is now owned by Universal Music Group.
  Fact 0.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 1: MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
  Fact 1.0: MCA Records was an American record label owned by MCA Inc.
  Fact 1.1: MCA Inc. later gave way to the larger MCA Music Entertainment Group.
  Fact 1.2: MCA Music Entertainment Group is now Universal Music Group.
  Fact 1.3: MCA Records was part of MCA Music Entertainment Group until its dissolution in 2003.
  Fact 1.4: MCA Records' country division is MCA Nashville.
  Fact 1.5: MCA Nashville is a still active imprint of Universal Music Group Nashville.
Sentence 2: MCA Records picked up the reissue rights for "Con-Test", as well as Nash's "American Band-ages" in 1986, but the abrupt change in record labels led to a near-absence of promotion for both records.
  Fact 2.0: MCA Records picked up the reissue rights for 'Con-Test' in 1986.
  Fact 2.1: MCA Records picked up the reissue rights for Nash's 'American Band-ages' in 1986.
  Fact 2.2: The abrupt change in record labels led to a near-absence of promotion for both records.
Sentence 3: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 3.0: Santa Monica was long inhabited by the Tongva people.
  Fact 3.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 3.2: The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà.
  Fact 3.3: The party of Gaspar de Portolà camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769.
  Fact 3.4: There are two different versions of the naming of the city.
  Fact 3.5: One version says the city was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 3.6: The feast day of Saint Monica is actually May 4.
  Fact 3.7: Another version says the city was named by Juan Crespí on account of a pair of springs.
  Fact 3.8: The pair of springs, the Kuruvungna Springs (Serra Springs), were reminiscent of the tears that Saint Monica shed over her son's early impiety.

Retrieved items:
<item 1>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 1>

<item 2>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 2>

<item 3>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 3>

<item 4>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 4>

<item 5>
Con-Test
MCA Records picked up the reissue rights for "Con-Test", as well as Nash's "American Band-ages" in 1986, but the abrupt change in record labels led to a
near-absence of promotion for both records.
</item 5>

<item 6>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 6>

<item 7>
Hints Allegations and Things Left Unsaid
Hints Allegations and Things Left Unsaid is the debut studio album by the American rock band Collective Soul. It was originally released on an indie label in
Atlanta called Rising Storm Records in 1993. The track "Shine" gained the band attention thanks to college radio. They later signed on with Atlantic Records and
the album was released on CD in 1994 under the Atlantic label.
</item 7>

<item 8>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 8>

<item 9>
Life, Love & Hope
Life, Love & Hope is the sixth studio album by American rock band Boston. It was released on December 3, 2013 by Frontiers Records, making it their first studio
album in eleven years. It is the first album released following the death of Brad Delp. Delp recorded vocals on the songs "Didn't Mean to Fall in Love", "Sail
Away", "Someone", and "Te Quiero Mia", the last of which being a re-arrangement of "I Had a Good Time", from "Corporate America".
</item 9>

<item 10>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 10>
=== END ITEM id=c21f25f85fa22945 ===

=== ITEM id=669209b8de772295 ===
Gold sentences and facts:
Sentence 0: A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger that has the cheese inside the meat patty instead of on top, resulting in a melted core of cheese within the patty. Two bars in Minneapolis claim to be the inventor of the burger, though other bars and restaurants have created their own interpretations on the style.
  Fact 0.0: A Jucy Lucy (sic), also spelled Juicy Lucy, is a cheeseburger.
  Fact 0.1: A Jucy Lucy has the cheese inside the meat patty instead of on top.
  Fact 0.2: A Jucy Lucy results in a melted core of cheese within the patty.
  Fact 0.3: Two bars in Minneapolis claim to be the inventor of the burger.
  Fact 0.4: Other bars and restaurants have created their own interpretations of the Jucy Lucy style.
Sentence 1: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 1.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 1.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 1.2: The Mississippi River flows entirely in the United States.
  Fact 1.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 1.4: The Mississippi River rises in northern Minnesota.
  Fact 1.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 1.6: The Mississippi River's watershed drains all or parts of 31 U.S. states.
  Fact 1.7: The Mississippi River's watershed drains all or parts of 2 Canadian provinces.
  Fact 1.8: The Mississippi River's watershed lies between the Rocky and Appalachian Mountains.
  Fact 1.9: The Mississippi River ranks as the fourth-longest river in the world.
  Fact 1.10: The Mississippi River ranks as the fifteenth-largest river in the world by discharge.
  Fact 1.11: The Mississippi River borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the confluence of the Mississippi River with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 2.3: Minneapolis is abundantly rich in water.
  Fact 2.4: Minneapolis has 13 lakes.
  Fact 2.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.6: Many of Minneapolis's water features are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 2.7: Minneapolis was once the world's flour milling capital.
  Fact 2.8: Minneapolis was once a hub for timber.
  Fact 2.9: The city of Minneapolis and its surrounding region is the primary business center between Chicago and Seattle.
  Fact 2.10: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.11: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.12: Minneapolis is an integral link to the global economy.
  Fact 2.13: Minneapolis is categorized as a global city.

Retrieved items:
<item 1>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 1>

<item 2>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 2>

<item 3>
I-35W Saint Anthony Falls Bridge
The I-35W Saint Anthony Falls Bridge crosses the Saint Anthony Falls of the Mississippi River in Minneapolis, Minnesota in the U.S., carrying north-south
traffic on Interstate Highway 35W. The ten-lane bridge replaced the I-35W Mississippi River bridge, which collapsed on August 1, 2007. It was planned and is
maintained by the Minnesota Department of Transportation (Mn/DOT). The planning, design, and construction processes were completed more quickly than normal
because Interstate 35W is a critical artery for commuters and truck freight. The bridge opened September 18, 2008, well ahead of the original goal of December
24.
</item 3>

<item 4>
Riverside Plaza
Riverside Plaza is a modernist and brutalist apartment complex designed by Ralph Rapson that opened in Minneapolis, Minnesota in 1973. Situated on the edge of
downtown Minneapolis in the Cedar-Riverside neighborhood, and next to both the University of Minnesota's West Bank and Augsburg University, the site contains
the 39-story McKnight Building, the tallest structure outside of the city's central business district. Initially known as Cedar Square West, exterior shots of
the complex were featured on television as the residence of Mary Richards in sixth and seventh seasons of "The Mary Tyler Moore Show".
</item 4>

<item 5>
Jucy Lucy
A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger that has the cheese inside the meat patty instead of on top, resulting in a melted core of cheese within the
patty. Two bars in Minneapolis claim to be the inventor of the burger, though other bars and restaurants have created their own interpretations on the style.
</item 5>

<item 6>
Minneapolis BNSF Rail Bridge
Minneapolis BNSF Rail Bridge is a combination plate girder bridge and truss bridge that spans the main channel of the Mississippi River between downtown
Minneapolis, Minnesota and Nicollet Island in Minneapolis. It is located adjacent to the current Federal Reserve Bank of Minneapolis.
</item 6>

<item 7>
I-35W Mississippi River bridge
The I-35W Mississippi River bridge (officially known as Bridge 9340) was an eight-lane, steel truss arch bridge that carried Interstate 35W across the Saint
Anthony Falls of the Mississippi River in Minneapolis, Minnesota, United States. The bridge opened in 1967 and was Minnesota's third busiest, carrying 140,000
vehicles daily. It had a catastrophic failure during the evening rush hour on August 1, 2007, killing 13 people and injuring 145. The NTSB cited a design flaw
as the likely cause of the collapse, noting that a too-thin gusset plate ripped along a line of rivets, and additional weight on the bridge at the time
contributed to the catastrophic failure.
</item 7>

<item 8>
10th Avenue Bridge
The 10th Avenue Bridge crosses the Mississippi River near downtown Minneapolis, Minnesota and also in proximity to the University of Minnesota. The bridge was
formerly called the Cedar Avenue Bridge from days prior to the construction of the I-35W bridge when it connected to Cedar Ave. The bridge connects 10th Avenue
Southeast, on the east side of the Mississippi River to 19th Avenue South, on the west side. The bridge is considered the crowning achievement of Minneapolis
city engineer Kristoffer Olsen Oustad, who was one of four prominent Norwegian-American men who designed major structures in the region. It was added to the
National Register of Historic Places in 1989, and also marks the downstream boundary of the Saint Anthony Falls Historic District. During the days immediately
following the I-35W bridge collapse, the 10th Avenue Bridge was closed to traffic, then later reopened; it was one of the most used locations from which to view
the wreckage and the recovery efforts.
</item 8>

<item 9>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 9>

<item 10>
Sauk Rapids Regional Bridge
The Sauk Rapids Regional Bridge is a bridge spanning the Mississippi River in the U. S. city of Sauk Rapids, Minnesota. Construction began on September 26,
2005; the bridge was completed in September 2007 and opened to traffic on October 23, 2007. The official dedication and ribbon-cutting ceremony took place on
November 16, 2007. The bridge replaced the former Sauk Rapids Bridge, located a short distance downriver, which was demolished in the fall and winter of
2007-2008.
</item 10>
=== END ITEM id=669209b8de772295 ===
