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

=== ITEM id=ec1d2ff8f7a3ed42 ===
Gold sentences and facts:
Sentence 0: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 0.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 0.1: Toyota and Nissan (then known as Datsun) introduced larger cars.
  Fact 0.2: The larger cars introduced by Toyota and Nissan included the Toyota Corona Mark II.
  Fact 0.3: The larger cars introduced by Toyota and Nissan included the Toyota Cressida.
  Fact 0.4: The larger cars introduced by Toyota and Nissan included the Mazda 616.
  Fact 0.5: The larger cars introduced by Toyota and Nissan included the Datsun 810.
  Fact 0.6: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 0.7: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 0.8: A decade after the 1973 oil crisis, Honda, Toyota and Nissan opened US assembly plants.
  Fact 0.9: Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 0.10: Honda, Toyota and Nissan established their luxury divisions, Acura, Lexus and Infiniti, respectively.
  Fact 0.11: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands.
Sentence 1: Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5 Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France 3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China 1,715,871
  Fact 1.0: Rank Group Country Vehicles: Toyota, Japan, 10,213,486 vehicles.
  Fact 1.1: Rank Group Country Vehicles: Volkswagen Group, Germany, 10,126,281 vehicles.
  Fact 1.2: Rank Group Country Vehicles: Hyundai, South Korea, 7,889,538 vehicles.
  Fact 1.3: Rank Group Country Vehicles: General Motors, United States, 7,793,066 vehicles.
  Fact 1.4: Rank 5: Ford, United States, 6,429,485 vehicles.
  Fact 1.5: Rank 6: Nissan, Japan, 5,556,241 vehicles.
  Fact 1.6: Rank 7: Honda, Japan, 4,999,266 vehicles.
  Fact 1.7: Rank 8: Fiat Chrysler Automobiles, Italy / United States, 4,681,457 vehicles.
  Fact 1.8: Rank 9: Renault, France, 3,373,278 vehicles.
  Fact 1.9: Rank 10: PSA, France, 3,152,787 vehicles.
  Fact 1.10: Rank 11: Suzuki, Japan, 2,945,295 vehicles.
  Fact 1.11: Rank 12: SAIC, China, 2,566,793 vehicles.
  Fact 1.12: Rank 13: Daimler, Germany, 2,526,450 vehicles.
  Fact 1.13: Rank 14: BMW, Germany, 2,359,756 vehicles.
  Fact 1.14: Rank 15: Changan, China, 1,715,871 vehicles.
Sentence 2: A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales for the F - Sport variants starting in July of the same year.
  Fact 2.0: A facelift was designed through late 2010.
  Fact 2.1: The facelift was patented on 7 January 2011 under design registration number 001845801-0004.
  Fact 2.2: The facelift was unveiled at the March 2012 Geneva Motor Show.
  Fact 2.3: The facelift included new wheels, interior colors, new head and tail lamps and new grilles.
  Fact 2.4: The facelift introduced new LED running lights.
  Fact 2.5: The F Sport was introduced with a honeycomb grille.
  Fact 2.6: The F Sport has an 8-speed automatic transmission.
  Fact 2.7: The F Sport has a unique sporty interior.
  Fact 2.8: In the US, the new model uses the Lexus Enform telematics system.
  Fact 2.9: The Lexus Enform telematics system includes the Safety Connect SOS system and Shazam tagging.
  Fact 2.10: Sales began worldwide in April 2012 for the RX 350 and RX 450h.
  Fact 2.11: Sales of the F Sport variants started in July 2012.

Retrieved items:
<item 1>
Nissan Fuga
The Nissan Fuga (Japanese: 日産・フーガ "Nissan Fūga") is a mid-size luxury sedan produced by Japanese automaker Nissan since October 2004. It is built on a wider,
stretched wheelbase version of the Nissan FM platform. After the Nissan Cima and Nissan President were discontinued in August 2010, the Fuga became Nissan's
flagship vehicle. In North America and Europe, the Fuga is sold as the second and third-generation Infiniti M (Q70 from 2014), where it has been the flagship of
the Infiniti luxury division of Nissan since 2006.
</item 1>

<item 2>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
</item 2>

<item 3>
Acura MDX
The Acura MDX, or Honda MDX as known in Japan and Australia (only the first generation was imported), is a mid-size three-row luxury crossover, produced by the
Japanese automaker Honda under its Acura luxury nameplate since 2000. The alphanumeric moniker stands for "Multi-Dimensional luxury". According to Honda, the
MDX is the best-selling three-row luxury crossover of all time, with cumulative U.S. sales expected to surpass 700,000 units before the end of 2014. It has
ranked as the second-best selling luxury crossover after the Lexus RX, which offers only two rows of seats.
</item 3>

<item 4>
Lexus RX
A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the
March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F
Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform
telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales
for the F - Sport variants starting in July of the same year.
</item 4>

<item 5>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 5>

<item 6>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 6>

<item 7>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 7>

<item 8>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 8>

<item 9>
Acura RDX
Second generation Acura RDX 2013 Acura RDX Overview Production Mar 2012 -- present Model years 2013 -- present Assembly East Liberty, Ohio, United States East
Liberty Auto Plant Powertrain Engine 3.0 L J30Y1 V6 (China Only) 3.5 L J35Y V6 Transmission 6 - speed automatic Dimensions Wheelbase 105.7 inches (9 foot 6
inches Length 183.7 inches (16 ft 7 inches Width 73 inches (6 foot 7 inches) Height 64.2 inches (5 foot 8 inches Curb weight 3,717 lb (1,686 kg) (FWD) 3,838 lb
(1,741 kg) (AWD)
</item 9>

<item 10>
Infiniti J30
The Infiniti J30, or Nissan Leopard J Ferie in Japan, was a rear wheel drive luxury car. The J30 went into production on April 7, 1992 as a 1993 model to
replace the M30 (which was a coupe), and was launched in the United States after its competitor, the Lexus GS. The car was designed to slot between the smaller
G20 and the larger Q45, as Infiniti's first mid-size sedan to compete directly with the Acura Legend. Also, it was fairly small but featured rounded styling
uncharacteristic of the crowded executive car class, that is now reminiscent of a four-door coupé. Chief designer for the J30 was Jerry Hirshberg, president of
Nissan Design International (NDI) and exterior designer Doug Wilson in 1988-1989. Design work was frozen in 1989. In a promotional video produced in 1994, it
was referred to as a "personal luxury sedan" as attempt to define it as a four-door coupé. It has the round looks of the Nissan Altima/Bluebird U13.
</item 10>
=== END ITEM id=ec1d2ff8f7a3ed42 ===

=== ITEM id=a76c8428b4557215 ===
Gold sentences and facts:
Sentence 0: Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
  Fact 0.0: Rosaline Patricia Irorefe Bozimo was born on 1 January 1946.
  Fact 0.1: Rosaline Patricia Irorefe Bozimo is a Nigerian lawyer.
  Fact 0.2: Rosaline Patricia Irorefe Bozimo was appointed Chief Justice of Delta State with effect from 23 March 2003.
  Fact 0.3: Rosaline Patricia Irorefe Bozimo retired on 1 January 2011.
  Fact 0.4: Rosaline Patricia Irorefe Bozimo was succeeded by Honorable Justice Abiodun Smith.
Sentence 1: Esegine Allen (born 28 March 1986), better known by his stage name Orezi, is a Nigerian musician from Delta State. He rose to prominence with his song "Rihanna" in 2013.
  Fact 1.0: Esegine Allen was born on 28 March 1986.
  Fact 1.1: Esegine Allen, better known by his stage name Orezi, is a Nigerian musician from Delta State.
  Fact 1.2: Orezi rose to prominence with his song 'Rihanna' in 2013.

Retrieved items:
<item 1>
R. Banumathi
R. Banumathi (born 20 July 1955) is a judge of the Supreme Court of India. She is from Tamil Nadu and the sixth woman to be a Judge of the Indian Supreme Court.
Earlier, she had served as the Chief Justice of Jharkhand High Court and judge at Madras High Court.
</item 1>

<item 2>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 2>

<item 3>
Chief Judge of Rivers State
As of 2016, Adama Lamikanra is currently the acting Chief Judge of Rivers State. She is preceded by Daisy W. Okocha, the first woman to ever serve in that
office.
</item 3>

<item 4>
Rosaline Bozimo
Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She
retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
</item 4>

<item 5>
Festus Olabode Ola
Festus Olabode Ola (born 12 November 1956) was elected Senator for Ekiti Central constituency of Ekiti State, Nigeria, taking office on 30 June 2009. He is a
member of the Action Congress (AC) party.
</item 5>

<item 6>
Orezi
Esegine Allen (born 28 March 1986), better known by his stage name Orezi, is a Nigerian musician from Delta State. He rose to prominence with his song "Rihanna"
in 2013.
</item 6>

<item 7>
Friday Osanebi
Friday Ossai Osanebi (born August 7, 1980) is a Nigerian and a member of the Delta State House of Assembly the Lawmaker representing Ndokwa East Local
Government Constituency in the State House of Assembly.
</item 7>

<item 8>
Bart Magunda Katureebe
Bart Magunda Katureebe is a Ugandan judge and the Chief Justice of Uganda. He was appointed to that position on 5 March 2015. Before that, he was a justice of
the Supreme Court of Uganda.
</item 8>

<item 9>
Fidelia Njeze
Fidelia Akuabata Njeze (born 8 June 1964) is the current Nigerian Ambassador to Switzerland and Liechtenstein. Njeze was previously appointed Nigerian minister
of Aviation on 6 April 2010, when Acting President Goodluck Jonathan announced his new cabinet. Before that appointment, she served as Minister of State for
Agriculture and Water Resources and also Minister of State for Defence in the cabinet of late President Umaru Yar'Adua.
</item 9>

<item 10>
Sulaiman Mohammed Nazif
Sulaiman Mohammed Nazif (born 14 April 1970) was elected Senator for the Bauchi North constituency of Bauchi State, Nigeria, taking office on 29 May 2007. He
was elected on the Action Congress (AC) platform.
</item 10>
=== END ITEM id=a76c8428b4557215 ===

=== ITEM id=9567ea57bf770821 ===
Gold sentences and facts:
Sentence 0: In its early years of existence, the smooth jazz format was considered to be a form of AC, although it was mainly instrumental, and related a stronger resemblance to the soft AC-styled music. For many years, artists like George Benson, Kenny G and Dave Koz had crossover hits that were played on both smooth jazz and soft AC stations.
  Fact 0.0: In its early years of existence, the smooth jazz format was considered to be a form of AC.
  Fact 0.1: Smooth jazz was mainly instrumental.
  Fact 0.2: In its early years, smooth jazz related a stronger resemblance to soft AC-styled music.
  Fact 0.3: For many years, George Benson, Kenny G and Dave Koz had crossover hits.
  Fact 0.4: The crossover hits were played on both smooth jazz and soft AC stations.
Sentence 1: Hello Tomorrow is the ninth studio album by saxophone player Dave Koz. It was his first album released by Concord Records on October 19, 2010. Koz himself provided vocals on "This Guy's in Love with You". The album peaked at number 1 on Billboard Jazz Albums chart. on November 30, 2011, the album received a Nomination in 54th Grammy Awards for Best Pop Instrumental Album.
  Fact 1.0: Hello Tomorrow is the ninth studio album by saxophone player Dave Koz.
  Fact 1.1: Hello Tomorrow was Dave Koz's first album released by Concord Records.
  Fact 1.2: Hello Tomorrow was released by Concord Records on October 19, 2010.
  Fact 1.3: Dave Koz himself provided vocals on "This Guy's in Love with You" on Hello Tomorrow.
  Fact 1.4: Hello Tomorrow peaked at number 1 on the Billboard Jazz Albums chart.
  Fact 1.5: On November 30, 2011, Hello Tomorrow received a nomination in the 54th Grammy Awards.
  Fact 1.6: The Grammy nomination was for Best Pop Instrumental Album.

Retrieved items:
<item 1>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 1>

<item 2>
Both Sides, Now
``Both Sides, Now ''is a song by Joni Mitchell, and one of her best - known songs. First recorded by Judy Collins in 1967, Collins' version was a top - ten hit
on the U.S. singles chart during the fall of 1968. It subsequently appeared on Mitchell's 1969 album Clouds. Mitchell re-recorded the song in a lush,
orchestrated fashion for her 2000 album Both Sides Now. In April 2000, Mitchell sang the song with a 70 - piece orchestra at the end of an all - star
celebration for her at the Hammerstein Ballroom in New York City.
</item 2>

<item 3>
Arturo Tappin
Arturo Tappin is a smooth jazz and jazz/reggae saxophonist from Barbados. He has performed with Roberta Flack, Monty Alexander, and on an album by Luther
Vandross.
</item 3>

<item 4>
It's What's Happenin'
It's What's Happenin' (subtitled The Varitone Sound of Clark Terry) is an album by American jazz trumpeter Clark Terry featuring performances recorded in 1967
for the Impulse! label. Remastered in 2012 to commemorate the 50th anniversary of Impulse! Records, it was reissued together with Terry's only other record for
the label as a solo leader, "The Happy Horns of Clark Terry".
</item 4>

<item 5>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 5>

<item 6>
You Were on My Mind
``You Were on My Mind ''is a popular song written by Sylvia Fricker in 1962 in a bathtub in a suite at the Hotel Earle in Greenwich Village. She wrote it in the
bathroom because`` it was the only place... the cockroaches would not go''. It was originally performed by Fricker and her then husband - to - be Ian Tyson as
the duo Ian & Sylvia and they recorded it for their 1964 album, Northern Journey. It was published in sheet form by M. Witmark & Sons of New York City in 1965.
In 1965 the song was covered in an up - tempo version, with slightly altered lyrics and melody by the California pop quintet We Five. Their recording reached #
3 on the Billboard Hot 100 chart in September 1965 and topped the Billboard easy listening chart for five weeks. Billboard ranked the record as the No. 4 song
of 1965. The performance by We Five is noteworthy for the gradual buildup in intensity, starting off somewhat flowing and gentle, increasing in intensity in the
third stanza and remaining so through the fourth stanza. The fifth and final stanza starts off gently and concludes very intensely, ending with a series of
guitar chords.
</item 6>

<item 7>
Live from Austin, TX (Eric Johnson album)
Live from Austin, TX is Eric Johnson's first live album, released in November 2005. The album showcases Johnson's seminal 1988 performance at "Austin City
Limits". The performance includes a number of songs from "Ah Via Musicom", the album that a few years later would launch Johnson to fame as well as a pair of
Jimi Hendrix covers.
</item 7>

<item 8>
Unmistakably Lou
Unmistakably Lou is an album by American R&B singer Lou Rawls, released in 1977 on the Philadelphia International Records label. It was Rawls' second PIR album
and performed respectably (#14 R&B and #41 pop), although its sales fell well short of his 1976 PIR debut "All Things in Time". Only one single, "See You When I
Git There", was released from the album in the US; alongside "You'll Never Find Another Love Like Mine" and "Lady Love", it remains one of Rawls' best-known PIR
songs. Like its predecessor, "Unmistakably Lou" is a well-regarded album for its mix of high-quality Philadelphia soul songs and other more jazz-influenced
tracks (atypical and distinctive for a PIR production). Rawls won the Grammy Award for Best Male R&B Vocal Performance for the album in 1978.
</item 8>

<item 9>
Stayin' Alive
The music video for the song is of a completely different concept from Saturday Night Fever. It depicts the group singing the song on an abandoned subway
terminal set at MGM Studios, directly adjacent to the one where Sgt. Pepper's Lonely Hearts Club Band was being filmed at the same time. This set featured
buildings and a train station, among others.
</item 9>

<item 10>
The Stars Look Very Different Today
The Stars Look Very Different Today is the 11th album by bassist Ben Allison. It was released on Allison's own Sonic Camera label on December 3, 2013.
</item 10>

<item 11>
Time Remembered: John McLaughlin Plays Bill Evans
Time Remembered: John McLaughlin Plays Bill Evans is an album by the John McLaughlin Trio. It was recorded in March 1993 and released on the Verve label in
1993. The album reached number 10 in the Billboard Top Jazz Albums chart.
</item 11>

<item 12>
K. B. Blues
K. B. Blues is an album by guitarist Kenny Burrell recorded in 1957 and originally released on the Japanese Blue Note label in 1979. The tracks were reissued on
CD as part of "" but incorrectly identified as being recorded in 1956.
</item 12>

<item 13>
Foolin' Myself
Foolin' Myself is an album of trio performances by the American jazz pianist Jaki Byard recorded in 1988 and released on the Italian Soul Note label.
</item 13>

<item 14>
Studio Sessions, New York 1962
Studio Sessions, New York 1962 is the third volume of "The Private Collection" a series of recordings made by American pianist, composer and bandleader Duke
Ellington for his personal collection which was first released on the LMR label in 1987 and later on the Saja label.
</item 14>

<item 15>
Plenty, Plenty Soul
Plenty, Plenty Soul is an album by American jazz vibraphonist Milt Jackson featuring performances recorded in 1957 and released on the Atlantic label.
</item 15>

<item 16>
Stuck in the Middle with You
``Stuck in the Middle ''was released on Stealers Wheel's 1972 eponymous debut album. Gerry Rafferty provided the lead vocals, with Joe Egan singing harmony. It
was produced by Jerry Leiber and Mike Stoller. Rafferty's lyrics are a dismissive tale of a music industry cocktail party written and performed as a pastiche of
Bob Dylan.
</item 16>

<item 17>
Seeds from the Underground
Seeds from the Underground is a studio album by Kenny Garrett. It was released on April 10, 2012, on Mack Avenue Records and received two Grammy nominations in
Best Jazz Instrumental Album and Best Improvised Jazz Solo categories, as well as a NAACP Image Award nomination in Outstanding Jazz Album category, a Soul
Train Award nomination in Best Traditional Jazz Artist/Group category, a Jazz Awards nomination for Alto Saxophonist of the Year and an Echo Award win in the
Saxophonist of the Year category.
</item 17>

<item 18>
June Rochelle
June Rochelle is an American contemporary gospel singer, songwriter, executive media producer, editor, and talent scout from Indianapolis, Indiana. Her music
infuses gospel, soul, pop, r&b, and jazz. Her debut album, "Changing Places", garnered a Grammy ballot. Her next albums are "Play This", and "June Rochelle
Christmas" ' Rochelle is the first African-American to headline ABC's-RTV6 Circle of Lights. She was previously a backing vocalist for Diana Ross and Celine
Dion. June Rochelle is also the founder of "Good Deeds People" a "public-benefit" charity and June Rochelle Media.
</item 18>

<item 19>
Koerner, Ray & Glover
Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray
on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
</item 19>

<item 20>
More Blues and the Abstract Truth
More Blues and the Abstract Truth is an album by American jazz composer, conductor and arranger Oliver Nelson featuring performances recorded in 1964 for the
Impulse! label.
</item 20>

<item 21>
Three for Shepp
Three for Shepp is the debut album by American saxophonist Marion Brown featuring performances recorded in 1966 for the Impulse! label.
</item 21>

<item 22>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 22>

<item 23>
Soul Train
Soul Train was an American music - dance television program which aired in syndication from October 2, 1971 to March 25, 2006. In its 35 - year history, the
show primarily featured performances by R&B, soul, dance / pop and hip hop artists, although funk, jazz, disco and gospel artists also appeared. The series was
created by Don Cornelius, who also served as its first host and executive producer.
</item 23>

<item 24>
Multidirection
Multidirection is the second album by American jazz pianist Kenny Cox featuring performances recorded in 1969 and released on the Blue Note label. The album was
reissued as bonus tracks with Cox's first Blue Note album "Introducing Kenny Cox".
</item 24>

<item 25>
Hellos and Goodbyes
Hellos & Goodbyes by Buck-O-Nine was released in 2000 on Offramp Records, and consists of fifteen tracks recorded at a live performance in Japan in 1999, plus
five previously unreleased studio tracks. This album features drummer Jeff Hawthorne, who became the band's permanent drummer in 1998, and bassist John Bell,
who joined the band just a few weeks prior to their tour of Japan. In fact, Bell's first live performances with the band were on this tour. The studio tracks
were recorded later in 1999, at the same studio where "Libido" was recorded. Offramp Records was a label started by singer Jon Pebsworth and his wife Laura. The
label also released an album by The Scrimmage Heroes, band Buck-O-Nine toured with on its last U.S. tour. The tour ended prematurely when John Bell became ill
and required emergency surgery.
</item 25>

<item 26>
Tex Beneke
Gordon Lee "Tex" Beneke (February 12, 1914 – May 30, 2000) was an American saxophonist, singer, and bandleader. His career is a history of associations with
bandleader Glenn Miller and former musicians and singers who worked with Miller. His band is also associated with the careers of Eydie Gormé, Henry Mancini and
Ronnie Deauville. Beneke also solos on the recording the Glenn Miller Orchestra made of their popular song "In The Mood" and sings on another popular Glenn
Miller recording, "Chattanooga Choo Choo". Jazz critic Will Friedwald considers Beneke to be one of the major blues singers who sang with the big bands of the
early 1940s.
</item 26>

<item 27>
Here Comes the Hotstepper
``Here Comes the Hotstepper ''is a song co-written and recorded by Jamaican dancehall artist Ini Kamoze. It was released as the lead single from his 1994 album
Here Comes the Hotstepper.
</item 27>

<item 28>
The Main Attraction (album)
The Main Attraction is an album by American jazz guitarist Grant Green featuring performances recorded in 1976 and released on the Kudu label.
</item 28>

<item 29>
Just the Two of Us (Grover Washington Jr. song)
``Just the Two of Us ''Single by Grover Washington Jr. & Bill Withers from the album Winelight B - side`` Make Me a Memory (Sad Samba)'' Released February 1981
Recorded 1980 Genre R&B jazz Length 7: 23 (album version) 3: 58 (7 ''edit) Label Elektra Records Songwriter (s) Bill Withers, Ralph MacDonald, William Salter
Producer (s) Grover Washington Jr., Ralph MacDonald Grover Washington Jr. singles chronology ``Winelight'' (1980)`` Just the Two of Us ''(1981) ``Be Mine
(Tonight)'' (1982)`` Winelight ''(1980) ``Just the Two of Us'' (1981)`` Be Mine (Tonight) ''(1982)
</item 29>

<item 30>
Opus de Jazz
Opus de Jazz (subtitled A Hi-Fi Recording for Flute, Vibes, Piano, Bass, Drums) is an album by American jazz vibraphonist Milt Jackson featuring performances
recorded in 1955 and released on the Savoy label.
</item 30>

<item 31>
Toshiko Plays Billy Strayhorn
Toshiko Plays Billy Strayhorn (also released as A Tribute to Billy Strayhorn (JAM) and Dedications III (Alfa)) is a jazz album recorded by two different
configurations of the Toshiko Akiyoshi Trio in 1978. It was released on the Discomate record label (and later by Alfa Records) in Japan and on the JAM Record
label in the USA.
</item 31>

<item 32>
Live at Memory Lane
Live at Memory Lane is a live album by jazz cornetist Nat Adderley released on the Atlantic label featuring performances by Adderley's Quintet with Joe
Henderson, Joe Zawinul, Victor Gaskin, and Roy McCurdy.
</item 32>

<item 33>
Jam Session (album)
Jam Session is a live album by American trumpeters Clifford Brown, Clark Terry and Canadian trumpeter Maynard Ferguson featuring tracks recorded in early 1954
and released on the EmArcy label. The album was recorded at the same session that produced Dinah Washington's "Dinah Jams" and is often credited to the Clifford
Brown All Stars.
</item 33>

<item 34>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 34>

<item 35>
Lots More Blues, Rags and Hollers
Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
</item 35>

<item 36>
Tijuana Jazz
Tijuana Jazz is an album by American jazz vibraphonist Gary McFarland and trumpeter Clark Terry featuring performances recorded in 1965 for the Impulse! label.
The album was also released in the UK on the HMV label as CLP3541.
</item 36>

<item 37>
Saxophonic
Saxophonic is the seventh studio album by saxophone player Dave Koz. It was released by Capitol Records on October 7, 2003. The album peaked at number 2 on
Billboard Jazz Albums chart.
</item 37>

<item 38>
Turn Me On (Mark Dinning song)
``Turn Me On ''Single by Norah Jones from the album First Sessions / Come Away with Me Released 2003 Format CD single Recorded 2002 Genre Jazz, pop Length 2: 34
Label Blue Note Songwriter (s) John D. Loudermilk Producer (s) Lee Alexander, Norah Jones Norah Jones singles chronology`` Come Away with Me'' (2003) ``Turn Me
On ''(2003)`` Sunrise'' (2004) ``Come Away with Me ''(2003)`` Turn Me On'' (2004) ``Sunrise ''(2004)
</item 38>

<item 39>
Feelin' the Same Way
"Feelin' the Same Way" is a name of a song by Norah Jones released on her debut album "Come Away with Me". It was written by the songwriter Lee Alexander. The
song charted at number 72 on the UK Singles Chart, but it was not as successful as its successor, "Come Away with Me". The song was the second single released
from "Come Away with Me".
</item 39>

<item 40>
Sekou Lumumba
Sekou Lumumba is a Canadian musician, based in Toronto, who has been drummer for such artists and groups as The Illegal Jazz Poets, Thornley, Edwin & the
Pressure, Goodbye Glory, Ivana Santilli, Kardinal Offishall, Serena Ryder, 24-7 Spyz and Bedouin Soundclash.
</item 40>

<item 41>
Una Mas
Una Mas, on the front cover titled "Una Mas (One More Time)", is a jazz album by trumpeter Kenny Dorham and his quintet, released in 1963 on Blue Note as BLP
4127 and BST 84127. The album would be the next-to-last studio session led by the trumpeter, since after 1964, he began to fade and disappear from the jazz
scenes. "Una Mas" features three compositions by Dorham himself and the jazz ballad "If Ever I Would Leave You", originally composed by Loewe/Lerner for the
musical "Camelot".
</item 41>

<item 42>
A Modern Jazz Symposium of Music and Poetry
A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in
the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's
Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the
basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
</item 42>

<item 43>
Genius + Soul = Jazz
Genius + Soul = Jazz is a 1961 album by Ray Charles featuring big band arrangements by Quincy Jones and Ralph Burns. Charles is accompanied by two groups drawn
from members of The Count Basie Band and from the ranks of top New York session players. It was recorded at the Rudy Van Gelder Studio in two sessions on
December 26 and 27, 1960 and originally released on the Impulse! label as Impulse! A–2.
</item 43>

<item 44>
Danny Jacobs (actor)
``Afro Circus / I Like to Move It, ''performing as King Julien XIII's singing voice, along with Marty (Chris Rock) (2012)
</item 44>

<item 45>
Since You Been Gone
Rainbow's cover version, released in 1979 with Graham Bonnet on lead vocals, was a Top 10 single in the United Kingdom and was named the 82nd best hard rock
song of all time by VH1. Rainbow's version was used in a 2009 T - Mobile advertisement filmed at Liverpool Street station in London, England.
</item 45>

<item 46>
Be the One (album)
Be the One is the second studio album by Jackie Jackson, released on September 9, 1989. The musicians included Paul Jackson, Jr., Jeff Lorber, Robert Brookins
and Gerald Albright.
</item 46>

<item 47>
Adult contemporary music
In its early years of existence, the smooth jazz format was considered to be a form of AC, although it was mainly instrumental, and related a stronger
resemblance to the soft AC-styled music. For many years, artists like George Benson, Kenny G and Dave Koz had crossover hits that were played on both smooth
jazz and soft AC stations.
</item 47>

<item 48>
Mamie Smith
On February 14, 1920, Smith recorded "That Thing Called Love" and "You Can't Keep a Good Man Down" for Okeh Records, in New York City, after African-American
songwriter and bandleader Perry Bradford persuaded Fred Hagar to break the color barrier in black music recording. Okeh records would go on to record many
iconic songs by black musicians. Although this was the first recording by a black blues singer, the backing musicians were all white. Hagar had received threats
from Northern and Southern pressure groups saying they would boycott the company if he recorded a black singer. Despite these threats the record was a
commercial success and opened the door for more black musicians to record.
</item 48>

<item 49>
Barefoot on the Beach
Barefoot on the Beach is a smooth jazz album by American singer-songwriter Michael Franks, released in 1999 by Windham Hill Records.
</item 49>

<item 50>
Adult contemporary music
Another format, rhythmic AC, in addition to playing all the popular hot and soft AC music, past and present, places a heavy emphasis on disco as well as 1980s
and 1990s dance hits, such as those by Amber, C&C Music Factory and Black Box, and includes dance remixes of pop songs, such as the Soul Solution mix of Toni
Braxton's "Unbreak My Heart".
</item 50>

<item 51>
KMJQ
KMJQ, (Majic 102.1), is an Urban Adult Contemporary-formatted radio station located in Houston, Texas. Owned by Radio One, it is one of the most well-programmed
heritage urban contemporary stations in the U.S. and has a strong listenership repertoire among listeners in Houston. Co-owned with KBXX and KROI, its studios
are located in the Greenway Plaza district, and its 100 kW transmitter is based outside Missouri City, Texas. It is one of the high-ranking stations in Greater
Houston, commanding a Top 5 position according to Arbitron, with KMJQ sometimes reaching number-one on many reports.
</item 51>

<item 52>
The Golden 8
The Golden 8 is an album by American jazz drummer Kenny Clarke and Belgian jazz composer and pianist Francy Boland recorded in Köln in 1961 and released on the
Blue Note label. The album established the relationship which led to the formation of the Kenny Clarke/Francy Boland Big Band.
</item 52>

<item 53>
Leo Wright
Leo Wright (December 14, 1933 in Wichita Falls, Texas – January 4, 1991 in Vienna) was an American jazz musician who played alto saxophone, flute and clarinet.
He played with Charles Mingus, Kenny Burrell, Johnny Coles, Blue Mitchell and Dizzy Gillespie in the late 1950s, early 1960s and in the late 1970s.
</item 53>

<item 54>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 54>

<item 55>
3 'n the Mornin' (Part Two)
3 'N the Mornin' (Part Two) is a 1996 album by southern hip hop artist DJ Screw. It contains a collection of songs by Dirty South artists remixed using Screw's
trademark chopped and screwed style.
</item 55>

<item 56>
Study in Brown
Study in Brown (EmArcy Records, 1955) is a Clifford Brown and Max Roach album. The album consists predominantly of originals by members of the band. The songs
"Lands End", by tenor saxophonist Harold Land, and "Sandu", by Brown, have gone on to become jazz standards. The song "George's Dilemma" is also known as "Ulcer
Department". Brown's solo on "Cherokee" is among the most acclaimed solos in jazz.
</item 56>

<item 57>
The Suite Life on Deck
The show's theme song, ``Livin 'the Suite Life, ''was written by John Adair and Steve Hampton (who also wrote the themes for fellow Disney Channel series The
Suite Life of Zack & Cody, Phil of the Future, and Wizards of Waverly Place, as well as the theme for the ABC Kids series Power Rangers: RPM), with music
composed by Gary Scott (who also composed the music cues to signal scene changes and promo breaks, some of which are styled similarly to the theme), and is
performed by British singer Steve Rushton (who is only credited for performing the theme in the second season).
</item 57>

<item 58>
Thinking of Home
Thinking of Home is an album by jazz saxophonist Hank Mobley recorded on July 31, 1970 but not released by the Blue Note label until 1980. It features
performances by Mobley with Woody Shaw, Cedar Walton, Eddie Diehl, Mickey Bass, and Leroy Williams and was Mobley's final recordings for Blue Note, and his 26th
album on the label.
</item 58>

<item 59>
Hello Tomorrow (album)
Hello Tomorrow is the ninth studio album by saxophone player Dave Koz. It was his first album released by Concord Records on October 19, 2010. Koz himself
provided vocals on "This Guy's in Love with You". The album peaked at number 1 on Billboard Jazz Albums chart. on November 30, 2011, the album received a
Nomination in 54th Grammy Awards for Best Pop Instrumental Album.
</item 59>

<item 60>
Seattle
Seattle is considered the home of grunge music, having produced artists such as Nirvana, Soundgarden, Alice in Chains, Pearl Jam, and Mudhoney, all of whom
reached international audiences in the early 1990s. The city is also home to such varied artists as avant-garde jazz musicians Bill Frisell and Wayne Horvitz,
hot jazz musician Glenn Crytzer, hip hop artists Sir Mix-a-Lot, Macklemore, Blue Scholars, and Shabazz Palaces, smooth jazz saxophonist Kenny G, classic rock
staples Heart and Queensrÿche, and alternative rock bands such as Foo Fighters, Harvey Danger, The Presidents of the United States of America, The Posies,
Modest Mouse, Band of Horses, Death Cab for Cutie, and Fleet Foxes. Rock musicians such as Jimi Hendrix, Duff McKagan, and Nikki Sixx spent their formative
years in Seattle.
</item 60>

<item 61>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 61>

<item 62>
First Light (Freddie Hubbard album)
First Light is an album by jazz trumpeter Freddie Hubbard. Recorded in 1971, it features string arrangements by Don Sebesky. It was his third album released on
Creed Taylor's CTI label and features performances by Hubbard, Herbie Hancock, Eric Gale, George Benson, Ron Carter, Jack DeJohnette, Airto Moreira and Richard
Wyands. The album is part of a loose trilogy including his two previous records at the time, "Red Clay" and "Straight Life". "First Light" won a 1972 Grammy
Award for "Best Jazz Performance by a Group"
</item 62>

<item 63>
Airplay (band)
Airplay was a short-lived American band, formed by David Foster and Jay Graydon. The band released a self-titled album in 1980, containing "Nothin' You Can Do
About It" (originally recorded by The Manhattan Transfer) and a cover of the Earth, Wind & Fire hit "After the Love Has Gone", written by Foster and Graydon
with Bill Champlin.
</item 63>

<item 64>
In the Heat of the Night (TV series)
The theme song, ``In the Heat of the Night, ''was recorded by Quincy Jones, and is usually paired with`` They Call Me Mr. Tibbs'' on albums. Bill Champlin of
the band Chicago sang the opening theme song for the television series.
</item 64>

<item 65>
Comfortably Numb
After leaving Pink Floyd, Waters first performed ``Comfortably Numb ''at the 1990 concert staging of The Wall -- Live in Berlin on 21 July 1990. The event's
purpose was to commemorate the fall of the Berlin Wall. Roger Waters sang lead, Van Morrison sang Gilmour's vocal parts backed by Rick Danko and Levon Helm of
The Band, with guitar solos by Rick Di Fonzo and Snowy White, and backup by the Rundfunk Orchestra & Choir. This version was used in the Academy Award - winning
2006 film The Departed, directed by Martin Scorsese. It is also heard in the TV show episode of The Sopranos, titled`` Kennedy and Heidi'', when Christopher
Moltisanti plays The Departed soundtrack on his car stereo before a serious accident. Van Morrison's 2007 compilation album, Van Morrison at the Movies --
Soundtrack Hits includes this version.
</item 65>

<item 66>
Trigger Happy!
Trigger Happy! is the sole album led by American jazz double bassist Trigger Alpert which was recorded in 1956 for the Riverside label. The album was also
issued under Zoot Sims Al Cohn and Tony Scott's names as East Coast Sounds.
</item 66>

<item 67>
For Someone I Love
For Someone I Love is an album by vibraphonist Milt Jackson featuring big band performances arranged by Melba Liston recorded in 1963 and released on the
Riverside label.
</item 67>

<item 68>
Jazz Portraits: Mingus in Wonderland
Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus recorded in 1959 and released on the United Artists label. The
original release was titled Jazz Portraits and a subsequent edition titled Wonderland.
</item 68>

<item 69>
Salt Song
Salt Song is an album by jazz saxophonist Stanley Turrentine recorded for the CTI Note label featuring performances by Turrentine with an orchestra arranged by
Eumir Deodato. The CD rerelease added another track.
</item 69>

<item 70>
Blues in Time
Gerry Mulligan - Paul Desmond Quartet (later retitled Blues in Time) is a jazz album by Paul Desmond and Gerry Mulligan released in 1957 on the Verve label. The
idea for this album was born in 1954, then postponed till summer of 1957 when Desmond suggested to record some pieces together. Producer Norman Granz managed to
set up the recording date for the first session in August. "Blues in Time" was also reissued on Verve V 8478 with a different cover (see below).
</item 70>

<item 71>
Groovin' with Golson
Groovin' with Golson is the sixth album by saxophonist Benny Golson featuring performances recorded in 1959 and originally released on the New Jazz label.
</item 71>

<item 72>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 72>

<item 73>
Rain on the Window
Rain on the Window is an album by English saxophonist John Surman with organist Howard Moody recorded in 2006 and released on the ECM label.
</item 73>

<item 74>
2 Horns / 2 Rhythm
2 Horns / 2 Rhythm is an album by American jazz trumpeter Kenny Dorham featuring performances with Ernie Henry recorded in 1957 and released on the Riverside
label. This was Henry's last recording session.
</item 74>

<item 75>
I'm Still in Love with You (Al Green album)
I'm Still in Love with You is the fifth studio album by the American gospel and soul singer Al Green, released on October 23, 1972, on Hi Records. Recording
sessions took place during 1972. The album was produced solely by Willie Mitchell. The album peaked at number four on the US "Billboard" 200 and number one on
the US Top R&B/Hip-Hop Albums and produced four singles: "Love and Happiness" which was rated ninety-eight on "Rolling Stones"'s 500 Greatest Songs of All Time
as well as "I'm Still in Love with You" and "Look What You Done for Me" which were top five hits on the US Pop Chart. In 2003, the album was ranked number 285
on the 500 greatest albums of all time by "Rolling Stone".
</item 75>

<item 76>
Soundsigns
Soundsigns is an album by the American jazz saxophonist Dewey Redman of performances recorded in 1978 for the Galaxy label.
</item 76>

<item 77>
Love King
Love King is the third studio album by American recording artist and producer The-Dream, released June 29, 2010, on Radio Killa Records with distribution by Def
Jam Recordings. He produced the album with Christopher "Tricky" Stewart and Los Da Mystro. It expands on the suite-like production style and lyrical themes of
The-Dream's previous albums. His lyrics are characterized by arrogance and swagger, and deal with traditional R&B themes such as love, sex, money, and
infidelity. "Love King" has been noted by music writers for its layered musical elements and detailed production.
</item 77>

<item 78>
Pretty/Groovy
Pretty/Groovy is an album by jazz trumpeter Chet Baker recorded in 1953 and 1954 (with one track from 1957) and released on the World Pacific label in 1958. The
album compiles tracks previously released on the 1953 10 inch LP "Chet Baker Quartet featuring Russ Freeman" along with previously unissued recordings.
</item 78>

<item 79>
Crystal (Ahmad Jamal album)
Crystal is an album by American jazz pianist Ahmad Jamal featuring performances recorded in 1987 and released on the Atlantic label.
</item 79>

<item 80>
The Jazz Skyline
The Jazz Skyline is an album by American jazz vibraphonist Milt Jackson featuring performances recorded in 1956 and released on the Savoy label.
</item 80>

<item 81>
Bob Franceschini
Bob Franceschini (born 1961) is an American jazz saxophonist, songwriter, and arranger. He also plays clarinet and ethnic flutes. He has appeared on more than
eighty albums of other recording artists, including those of Mike Stern, Paul Simon, and Willie Colón. He, Bob Reynolds and Bob Hemenger have hosted two
saxophone retreats in Nashville called the Inside Outside Saxophone Retreat.
</item 81>

<item 82>
Where Will I Be Now
"Where Will I Be Now" is a pop single by the Bay City Rollers. It was the first of three singles released from their 1978 album "Strangers in the Wind". The
tune, written by British songwriter Chris East and featuring a lead vocal by Les McKeown, is an uptempo song with a heavily-orchestrated disco-style
arrangement. It was released as a 7" vinyl single in Japan, Germany, and the United States.
</item 82>

<item 83>
Wilber Morris
Wilber Morris recorded widely, and performed with such musicians as Pharoah Sanders, Sonny Simmons, Alan Silva, Joe McPhee, Horace Tapscott, Butch Morris,
Arthur Blythe, Charles Gayle, William Parker, and Billy Bang, Charles Tyler, Dennis Charles, Roy Campbell, Avram Fefer, Alfred 23 Harth, Borah Bergman and
Rashied Ali.
</item 83>

<item 84>
Summer Soft
Summer Soft is an album by American trumpeter Blue Mitchell recorded in 1977 and released on the Impulse! label in 1978.
</item 84>

<item 85>
African Guitar Summit
The nine musicians rehearsed and arranged for three days, sharing stories and experiences. On the fourth day the group debuted in a concert at CBC's Glenn Gould
Studio. The following three days were spent in CBC Studio 211 recording their self-titled CD. Everything was recorded live off the floor, in one or two takes.
</item 85>

<item 86>
The Music Never Stopped: Roots of the Grateful Dead
The Music Never Stopped: Roots of the Grateful Dead is a 1995 compilation album of songs, performed by the original artists, that the American rock group the
Grateful Dead covered and performed live throughout their career. Several of the tracks on this album can be found on no other compact disc, including "Rain and
Snow" as performed by Obray Ramsey and "Big Railroad Blues" by Cannon's Jug Stompers. The eclectic nature of the Grateful Dead's music is highlighted on this
album with the inclusion of songs from such diverse genres as folk ("Morning Dew", "Goin' Down This Road Feelin' Bad"), the blues ("The Red Rooster", "Turn On
Your Love Light"), country ("Mama Tried", "El Paso"), gospel ("Samson & Delilah"), and straight out rock and roll ("The Promised Land", "Not Fade Away").
</item 86>

<item 87>
Adult contemporary music
Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and
the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned
WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as
Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground
listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully
monetize the format and provide the foundation for financial success enjoyed to this day
</item 87>

<item 88>
Something Personal
Something Personal is an album by American jazz pianist Jack Wilson featuring performances recorded and released on the Blue Note label in 1967.
</item 88>

<item 89>
Here Come the Girls (song)
"Here Come the Girls" is a song written by Allen Toussaint and originally recorded by Ernie K-Doe and released in 1970. It failed to chart at that time.
</item 89>

<item 90>
Groovy Situation
"Groovy Situation" is a 1969 song written by Russell Lewis and Herman Davis, and first recorded by Mel and Tim. It became a hit single when recorded by Gene
Chandler on Mercury Records in 1970, in a version produced by Chandler.
</item 90>

<item 91>
Adult contemporary music
Artists contributing to this format include mainly soft rock/pop singers such as, Andy Williams, Johnny Mathis, Nana Mouskouri, Celine Dion, Julio Iglesias,
Frank Sinatra, Barry Manilow, Engelbert Humperdinck, and Marc Anthony.
</item 91>

<item 92>
Empire State of Mind
The song originally featured Hunte on the hook, but when Hunte and Sewell-Ulepic were asked if they thought anyone else would be more appropriate for the
chorus, Hunte suggested Keys. Mary J. Blige was also considered for the part, but Keys was chosen after Jay-Z heard the song's piano loop. "Empire State of
Mind" contains songwriting contributions from Keys and Shux. The song was described by critics as an "orchestral rap ballad" with "crashing piano chords" and a
"soaring" hook. It contains references to various locations in New York and its famous residents, while describing the city's essence. Profanity is present
throughout the song and, although it is usually included during live performances, it was omitted during the performance at Game 2 of the 2009 World Series.
</item 92>

<item 93>
M.F. Horn Two
M.F. Horn Two is a 1972 big band jazz album by Canadian jazz trumpeter Maynard Ferguson. It features cover versions of many songs that were popular in the years
leading up to its production, including: "Theme from Shaft" by Isaac Hayes, "Country Road" by James Taylor, "Mother" by John Lennon, "Spinning Wheel" by David
Clayton-Thomas and "Hey Jude" by The Beatles. It also features a track called "Free Wheeler" written by another highly regarded jazz trumpeter and flugelhorn
player, Kenny Wheeler.
</item 93>

<item 94>
Adult contemporary music
While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout
this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become
successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with
country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
</item 94>

<item 95>
John Mayer
Around this time Mayer announced that he was "closing up shop on acoustic sensitivity".  In the spring of 2005, Mayer formed the John Mayer Trio with bassist
Pino Palladino and drummer Steve Jordan, both of whom he had met through studio sessions. The trio combined blues and rock music. In October 2005 they opened
for the Rolling Stones and that November released a live album called Try! The band took a break in mid-2006.
</item 95>

<item 96>
The Littlest Hobo
Plots ranged from the simple ``dog - helps - person ''stories to secret agent - type adventures. The series theme song,`` Maybe Tomorrow'', was sung by Terry
Bush. In 2005, Bush commercially released the song on his debut album, entitled Maybe Tomorrow. The song was later used in a 2011 Dulux paint advertisement.
Additionally, in 2017, the song was in a Canada 150 Co-Op stores advertisement.
</item 96>

<item 97>
Guitar Moods
Guitar Moods is an album by American jazz guitarist Mundell Lowe featuring tracks recorded in 1956 for the Riverside label.
</item 97>

<item 98>
Reese and the Smooth Ones
Reese and the Smooth Ones is a 1969 album by the Art Ensemble of Chicago recorded in Paris for the French BYG Actuel label. It features performances by Lester
Bowie, Joseph Jarman, Roscoe Mitchell and Malachi Favors Maghostut.
</item 98>

<item 99>
Jazz Contemporary
Jazz Contemporary is an album by American jazz trumpeter Kenny Dorham featuring performances recorded in 1960 and released on the Time label. The album features
the recording debut of pianist Steve Kuhn.
</item 99>

<item 100>
Stevie Wonder
Wonder was put in the care of producer and songwriter Clarence Paul, and for a year they worked together on two albums. Tribute to Uncle Ray was recorded first,
when Wonder was still 11 years old. Mainly covers of Ray Charles's songs, it included a Wonder and Paul composition, ``Sunset ''. The Jazz Soul of Little Stevie
was recorded next, an instrumental album consisting mainly of Paul's compositions, two of which,`` Wondering'' and ``Session Number 112 '', were co-written with
Wonder. Feeling Wonder was now ready, a song,`` Mother Thank You'', was recorded for release as a single, but then pulled and replaced by the Berry Gordy song
``I Call It Pretty Music, But the Old People Call It the Blues ''as his début single; released summer 1962, it almost broke into the Billboard 100, spending one
week of August at 101 before dropping out of sight. Two follow - up singles,`` Little Water Boy'' and ``Contract on Love '', both had no success, and the two
albums, released in reverse order of recording -- The Jazz Soul of Little Stevie in September 1962 and Tribute to Uncle Ray in October 1962 -- also met with
little success.
</item 100>
=== END ITEM id=9567ea57bf770821 ===

=== ITEM id=0a51354b4c347bf4 ===
Gold sentences and facts:
Sentence 0: Cairo University is ranked as 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking) and 551-600 according to QS World University Rankings. American University in Cairo is ranked as 360 according to QS World University Rankings and Al-Azhar University, Alexandria University and Ain Shams University fall in the 701+ range. Egypt is currently opening new research institutes for the aim of modernising research in the nation, the most recent example of which is Zewail City of Science and Technology.
  Fact 0.0: Cairo University is ranked 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking).
  Fact 0.1: Cairo University is ranked 551-600 according to QS World University Rankings.
  Fact 0.2: American University in Cairo is ranked 360 according to QS World University Rankings.
  Fact 0.3: Al-Azhar University falls in the 701+ range.
  Fact 0.4: Alexandria University falls in the 701+ range.
  Fact 0.5: Ain Shams University falls in the 701+ range.
  Fact 0.6: Egypt is currently opening new research institutes to modernise research in the nation.
  Fact 0.7: The most recent example of Egypt's new research institutes is Zewail City of Science and Technology.
Sentence 1: At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School at the top of his class. He originally planned to continue his education in the United States, but then received an offer from the Conseil d’Etat to work as a legal advisor in the Ministry of Health.
  Fact 1.0: At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School.
  Fact 1.1: Ibrahim Shihata graduated at the top of his class.
  Fact 1.2: Ibrahim Shihata originally planned to continue his education in the United States.
  Fact 1.3: Ibrahim Shihata then received an offer from the Conseil d'Etat to work as a legal advisor in the Ministry of Health.

Retrieved items:
<item 1>
Ibrahim Shoukry
Ibrahim Shoukry was born on September 22, 1916 in Cairo to a wealthy well-reputed Egyptian family, son of Mahmoud Pasha Shoukry.
</item 1>

<item 2>
Jason Hu
Hu attended, then known as Big Tiger. He had relatively low friends, but that didn't matter. All that Jason Hu cared about was success. After graduating from
Taichung Municipal First High School, then known as Chu-jen (居仁, Hanyu Pinyin: Juren) High School, Jason Hu attended National Chengchi University where he
studied in the Diplomatic Studies Department, graduating in 1970. He attended the University of South Carolina from 1971–73 and pursued a master's degree in
international studies but had to withdraw due to his father's ailing health. He later studied in the United Kingdom, first to the University of Southampton,
where he studied International Relations, then to Balliol College, University of Oxford, where he received his PhD in International Relations in 1984.
</item 2>

<item 3>
London
A number of world-leading education institutions are based in London. In the 2014/15 QS World University Rankings, Imperial College London is ranked joint 2nd
in the world (alongside The University of Cambridge), University College London (UCL) is ranked 5th, and King's College London (KCL) is ranked 16th. The London
School of Economics has been described as the world's leading social science institution for both teaching and research. The London Business School is
considered one of the world's leading business schools and in 2015 its MBA programme was ranked second best in the world by the Financial Times.
</item 3>

<item 4>
Southampton
The University of Southampton, which was founded in 1862 and received its Royal Charter as a university in 1952, has over 22,000 students. The university is
ranked in the top 100 research universities in the world in the Academic Ranking of World Universities 2010. In 2010, the THES - QS World University Rankings
positioned the University of Southampton in the top 80 universities in the world. The university considers itself one of the top 5 research universities in the
UK. The university has a global reputation for research into engineering sciences, oceanography, chemistry, cancer sciences, sound and vibration research,
computer science and electronics, optoelectronics and textile conservation at the Textile Conservation Centre (which is due to close in October 2009.) It is
also home to the National Oceanography Centre, Southampton (NOCS), the focus of Natural Environment Research Council-funded marine research.
</item 4>

<item 5>
Brigham Young University
In 2009, the university's Marriott School of Management received a No. 5 ranking by BusinessWeek for its undergraduate programs, and its MBA program was ranked
by several sources: No. 22 ranking by BusinessWeek, No. 16 by Forbes, and No. 29 by U.S. News & World Report. Among regional schools the MBA program was ranked
No. 1 by The Wall Street Journal's most recent ranking (2007), and it was ranked No. 92 among business schools worldwide in 2009 by Financial Times. For 2009,
the university's School of Accountancy, which is housed within the Marriott School, received two No. 3 rankings for its undergraduate program—one by Public
Accounting Report and the other by U.S. News & World Report. The same two reporting agencies also ranked the school's MAcc program No. 3 and No. 8 in the
nation, respectively. In 2010, an article in the Wall Street Journal listing institutions whose graduates were the top-rated by recruiters ranked BYU No. 11.
Using 2010 fiscal year data, the Association of University Technology Managers ranked BYU No.
</item 5>

<item 6>
Washington University in St. Louis
In 2013, Washington University received a record 30,117 applications for a freshman class of 1,500 with an acceptance rate of 13.7%. More than 90% of incoming
freshmen whose high schools ranked were ranked in the top 10% of their high school classes. In 2006, the university ranked fourth overall and second among
private universities in the number of enrolled National Merit Scholar freshmen, according to the National Merit Scholar Corporation's annual report. In 2008,
Washington University was ranked #1 for quality of life according to The Princeton Review, among other top rankings. In addition, the Olin Business School's
undergraduate program is among the top 4 in the country. The Olin Business School's undergraduate program is also among the country's most competitive,
admitting only 14% of applicants in 2007 and ranking #1 in SAT scores with an average composite of 1492 M+CR according to BusinessWeek.
</item 6>

<item 7>
Egypt
Cairo University is ranked as 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking) and 551-600 according to QS World University
Rankings. American University in Cairo is ranked as 360 according to QS World University Rankings and Al-Azhar University, Alexandria University and Ain Shams
University fall in the 701+ range. Egypt is currently opening new research institutes for the aim of modernising research in the nation, the most recent example
of which is Zewail City of Science and Technology.
</item 7>

<item 8>
Harvard University
Harvard has been highly ranked by many university rankings. In particular, it has consistently topped the Academic Ranking of World Universities (ARWU) since
2003, and the THE World Reputation Rankings since 2011, when the first time such league tables were published. When the QS and Times were published in
partnership as the THE-QS World University Rankings during 2004-2009, Harvard had also been regarded the first in every year. The University's undergraduate
program has been continuously among the top two in the U.S. News & World Report. In 2014, Harvard topped the University Ranking by Academic Performance (URAP).
It was ranked 8th on the 2013-2014 PayScale College Salary Report and 14th on the 2013 PayScale College Education Value Rankings. From a poll done by The
Princeton Review, Harvard is the second most commonly named "dream college", both for students and parents in 2013, and was the first nominated by parents in
2009. In 2011, the Mines ParisTech : Professional Ranking World Universities ranked Harvard 1st university in the world in terms of number of alumni holding CEO
position in Fortune Global 500 companies.
</item 8>

<item 9>
Ibrahim Shihata
At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School at the top of his class. He originally planned to continue his
education in the United States, but then received an offer from the Conseil d’Etat to work as a legal advisor in the Ministry of Health.
</item 9>

<item 10>
Florida International University College of Law
The 2017 U.S. News & World Report's ``Best Law School Rankings ''ranked the FIU College of Law at 100 in the United States. This represents an increase of more
than 51 spots since 2009.
</item 10>
=== END ITEM id=0a51354b4c347bf4 ===
