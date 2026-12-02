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

=== ITEM id=d5a04a575fe572c4 ===
Gold sentences and facts:
Sentence 0:  The S70 was essentially a facelifted 850 saloon.
  Fact 0.0: The S70 was essentially a facelifted 850 saloon.
Sentence 1: The Volvo 850 is a compact executive car that was produced by the Swedish manufacturer Volvo Cars from 1991 to 1996.
  Fact 1.0: The Volvo 850 is a compact executive car.
  Fact 1.1: The Volvo 850 was produced by the Swedish manufacturer Volvo Cars.
  Fact 1.2: The Volvo 850 was produced from 1991 to 1996.
Sentence 2:  The 850 was the first front-wheel drive vehicle from Volvo to be sold in North America and also the first all-wheel drive Volvo.
  Fact 2.0: The Volvo 850 was the first front-wheel drive vehicle from Volvo to be sold in North America.
  Fact 2.1: The Volvo 850 was the first all-wheel drive Volvo.

Retrieved items:
<item 1>
Volvo 440/460
The Volvo 440 and 460 are versions of a small family car produced by the Swedish manufacturer Volvo between 1987 and 1996.

 The 440 was introduced in 1987, whilst the 460 followed in 1989.

 They were built at the NedCar factory in Born, The Netherlands.

 The 440 was a five door front wheel drive hatchback and the 460 a saloon.

 They shared many components with the already successful Volvo 480, including floorpan, front and rear suspension, engines, transmission and braking systems.
</item 1>

<item 2>
Volvo S90
The Volvo S90 is an executive sedan manufactured and marketed by Swedish automaker Volvo Cars since 2016.

 Its estate variant is called the Volvo V90.
</item 2>

<item 3>
Volvo S70
The Volvo S70 was a compact executive car produced by Volvo Cars from 1996 to 2000.

 The S70 was essentially a facelifted 850 saloon.

 The S70 was replaced with the Volvo S60.
</item 3>

<item 4>
Volvo 300 Series
The Volvo 300 Series is a rear wheel drive small family car sold as both a hatchback and (later) a conventional saloon from 1976 to 1991.

 It was launched in the Netherlands shortly after Volvo acquired a major stake in the passenger car division of DAF in 1973.

 The series consisted of the Volvo 340 (previously 343/345) and the later Volvo 360.
</item 4>

<item 5>
Volvo’s 480 (1986–95), its first front-wheel-drive car, shared components with the Dutch-built 440 hatchback and 460 sedan (1987–96). The rear-wheel-drive 300
Series (1976–91) comprised 340/343/345 and 360 models. The luxury 164 (1968–75) was a six-cylinder sedan; 46,008 were built. Volvo’s compact transverse SI6
straight-six debuted in 200
</item 5>

<item 6>
Volvo Halifax Assembly
The Volvo Halifax Assembly Plant located in Halifax, Nova Scotia was opened on 11 June 1963 by Prince Bertil.

 It was the first assembly plant Volvo opened outside of Sweden and the first non-domestic auto plant in North America.

 Volvo decided to open to the plant to bypass hefty North American import tariffs on foreign goods and to capitalize on the newly signed Canadian/American Auto
Pact.

 The plant was operated by Volvo Canada Limited (now Volvo Cars of Canada Corporation) in Toronto, Ontario and bridged the gap between Volvo of North America
(Rockleigh, New Jersey), Volvo headquarters and the flagship Torslanda plant in Gothenburg.
</item 6>

<item 7>
The 2001–02 Volvo Ocean Race was the event’s eighth edition and first under Volvo sponsorship and its new name. Stopovers in Germany, France and Sweden and a
revised points system aimed to keep competition close through the final leg. Volvo models described include the S40 (1995–2012), S90 (since 2016), C30
(2006–13), 850 (1991–96) and S70 (1996–2000); the V50 is
</item 7>

<item 8>
Volvo V50
"For the sedan variant of the car, see Volvo S40."
</item 8>

<item 9>
Volvo 480
The Volvo 480 is a compact car that was produced in Born, Netherlands, by Volvo from 1986 to 1995.

 It was the first front-wheel drive car made by the automaker.

 The 480 was available in only one body style on a automobile platform related to the Volvo 440/460 five door hatchback and four door sedan models.
</item 9>

<item 10>
SAIC-GM-Wuling, a SAIC/GM/Wuling joint venture based in Liuzhou, sells low-cost Wuling and Baojun vehicles; sales reached 1.445 million in 2012. Volvo’s
front-engined B609/B6F/B6FA midibus chassis ran from 1976–87. Volvo Car Gent, Volvo Cars’ Belgian plant, handles welding, painting and assembly and became
Flanders’ sole car factory in 2014. Xi’an
</item 10>

<item 11>
Volvo S40
The Volvo S40 is a compact luxury car marketed and produced by the Swedish manufacturer Volvo Cars from 1995 to 2012 across two generations.
</item 11>

<item 12>
Volvo B6F
Volvo B609, Volvo B6F and Volvo B6FA were a series of front-engined midibus chassises manufactured by Volvo between 1976 and 1987.

 Its predecessor, the B54 was not a success, while the interim replacement, the BB57 was too large, so in 1976 Volvo launched the B609, which was in many ways
just a Volvo F6 truck chassis without the cab, which meant it had the engine mounted on top of the front axle.

 In 1978 it was replaced by the B6F, which was built in the same way, but a bit more adapted to bus needs.

 Volvo also introduced the B6FA, which was a more conventional front-engined chassis, and a bit larger too.

 While the B6F had max gross weight of 9.3 tonnes the B6FA would manage 12 tonnes.

 While production of the smaller B6F ended in 1982, the B6FA lasted until 1987.
</item 12>

<item 13>
Volvo FH
The Volvo FH is a heavy truck range produced by Swedish truck manufacturer Volvo Trucks.

 Introduced in late 1993 as FH12 and FH16, production still continues with the now the second generation of FH range model lineup.

 FH stands for Forward control High entry where numbers denominate engine capacity in litres.

 The FH range is one of the most successful truck series ever having sold more than 400,000 units worldwide.
</item 13>

<item 14>
Volvo SI6 engine
Volvo designed the SI6 ("short inline 6") straight-6 automobile engine for use in 2007 models.

 An evolution of the company's long-used straight-5 Volvo Modular engine, which itself is an evolution of the Volvo B6304 straight six engine, the SI6 can be
mounted transversely for front wheel drive or all wheel drive applications.

 Despite the added cylinder and displacement, the engine remains compact, and is in fact 1 mm shorter than the previous straight-5.

 The engine was initially offered in two displacements — a 3.0 L turbocharged version and a 3.2 L naturally aspirated version.

 Both offered variable cam timing, though only the turbo version varies both the intake and exhaust valves.

 On top of the variable cam timing used on the intake cam of the naturally aspirated engine it also had variable valve lift by using Cam Profile Switching
(CPS).
</item 14>

<item 15>
2001–02 Volvo Ocean Race
The 2001–02 Volvo Ocean Race was the eighth edition of the around-the-world sailing event Volvo Ocean Race, and the first under the name Volvo Ocean Race.

 For the 2001–02 the sponsorship of the race was taken over by Volvo and Volvo Cars.

 The race was renamed the Volvo Ocean Race.

 Stopovers were added in Germany, France, and Sweden being the Volvo's three biggest car markets in Europe.

 In addition the points system had been modified significantly in an effort to keep the race competitive until the final leg.

 The previous "points" race having been effectively won two full legs before the final gun.
</item 15>

<item 16>
Volvo P2 platform
The Volvo P2 platform is a global full-size unibody automobile platform developed and produced by Volvo.

 It is designed for single wheelbases and is adaptable to front- or all wheel drive configurations.

 It was developed by the automaker before its 1999 acquisition by Ford Motor Company, and debuted with the 1998 Volvo S80.
</item 16>

<item 17>
Volvo P80 platform
The Volvo P80 platform was a Swedish mid-size unibody automobile platform developed and produced by Volvo Cars.

 It was in use from 1991 to 2005.

 It is designed for different wheelbases in front-wheel drive configurations and was adapted to all wheel drive.

 It debuted with the 1991 Volvo 850 and again in autumn 1996 with the Volvo 850 AWD.

 Although heavily modified by TWR, the same basic chassis was used as the underpinnings for the C70.

 After the model year 2000 most P80 models were replaced by their P2 successors, with the exception of the C70 convertible which remained in production until
2005.

 A total of 1,360,522 cars based on this platform were built.
</item 17>

<item 18>
Volvo C30
The Volvo C30 is a near-luxury compact hatchback, manufactured and marketed by Volvo Cars for model years 2006-2013, available across its single generation as a
three-door hatchback.

 Powered by inline-four and straight-five engines, the C30 is variant of the Volvo S40/V50/C70 range, sharing the same Ford C1/Volvo P1 platform.

 Volvo marketed the C30 as a premium hatchback / sports coupe.
</item 18>

<item 19>
Volvo 164
The Volvo 164 is a 4-door, 6-cylinder luxury sedan unveiled by Volvo at the Paris Motor Show early in October 1968 and first sold as a 1969 model.

 46,008 164s were built before the car was superseded by the 264 in 1975.

 The 164 was Volvo's first venture into the luxury segment since the end of PV 60 production in 1950, and was the first six-cylinder Volvo since the PV800 last
produced in 1958.
</item 19>

<item 20>
Volvo 850
The Volvo 850 is a compact executive car that was produced by the Swedish manufacturer Volvo Cars from 1991 to 1996.

 Designed by Jan Wilsgaard it was available in saloon and estate body styles.

 The 850 was the first front-wheel drive vehicle from Volvo to be sold in North America and also the first all-wheel drive Volvo.

 The range was replaced for 1997 by the Volvo S70 and Volvo V70.
</item 20>
=== END ITEM id=d5a04a575fe572c4 ===

=== ITEM id=95ce7100439d10d9 ===
Gold sentences and facts:
Sentence 0: Edward Benjamin Britten, Baron Britten {'1': ", '2': ", '3': ", '4': "} (22 November 1913 – 4 December 1976) was an English composer, conductor and pianist.
  Fact 0.0: Edward Benjamin Britten, Baron Britten, lived from 22 November 1913 to 4 December 1976.
  Fact 0.1: Edward Benjamin Britten, Baron Britten, was an English composer.
  Fact 0.2: Edward Benjamin Britten, Baron Britten, was an English conductor.
  Fact 0.3: Edward Benjamin Britten, Baron Britten, was an English pianist.
Sentence 1: Béla Viktor János Bartók ( ; ] ; 25 March 1881 – 26 September 1945) was a Hungarian composer, pianist and an ethnomusicologist.
  Fact 1.0: Béla Viktor János Bartók lived from 25 March 1881 to 26 September 1945.
  Fact 1.1: Béla Viktor János Bartók was a Hungarian composer.
  Fact 1.2: Béla Viktor János Bartók was a Hungarian pianist.
  Fact 1.3: Béla Viktor János Bartók was a Hungarian ethnomusicologist.

Retrieved items:
<item 1>
String Quartet No. 6 (Bartók)
The String Quartet No. 6, Sz.

 114, BB 119, was the final string quartet that Béla Bartók wrote before his death.

 It was begun in August 1939 in Saanen, Switzerland, where Bartók was a guest of his patron, the conductor Paul Sacher.

 Shortly after he completed the Divertimento for String Orchestra on the 17th, he started on a commission for his friend, the violinist Zoltán Székely.

 Székely was acting as intermediary for the "New Hungarian Quartet", who had given the Budapest premiere of the String Quartet No. 5.

 With the outbreak of World War II and his mother's illness, Bartók returned to Budapest, where the quartet was finished in November.

 After his mother's death, Bartók decided to leave with his family for the United States.
</item 1>

<item 2>
Roma Symphony (Bizet)
The Symphony in C "Roma" is the second of Georges Bizet's symphonies.

 Unlike his first symphony, also in C major, which was written quickly at the age of 17, "Roma" was written over an eleven-year span, between the ages of 22 and
33 (he died at age 36).

 Bizet was never fully satisfied with it, subjecting it to a number of revisions, but died before finishing his definitive version.

 All four movements were performed in his lifetime, but never all on the same occasion.

 The full symphony in its latest revision was premiered in 1875, after his death.

 It is perhaps because of Bizet's dissatisfaction that the work is often said to be "unfinished".

 However, in the form in which it exists today, it is a complete work and is fully scored.

 It has been recorded a number of times but is not often heard on the concert platform.
</item 2>

<item 3>
Bloc Party
Bloc Party are an English indie rock band, currently composed of Kele Okereke (lead vocals, rhythm guitar, keyboards, sampler), Russell Lissack (lead guitar,
keyboards), Justin Harris (bass guitar, keyboards, saxophones, backing vocals) and Louise Bartle (drums, percussion).

 Former members Matt Tong and Gordon Moakes left the band in 2013 and 2015 respectively.

 Their brand of music, whilst rooted in rock, retains elements of other genres such as electronica and house music.

 The band was formed at the 1999 Reading Festival by Okereke and Lissack.

 They went through a variety of names before settling on Bloc Party in 2003.

 Moakes joined the band after answering an advert in "NME" magazine, while Tong was picked via an audition.

 Bloc Party got their break by giving BBC Radio 1 DJ Steve Lamacq and Franz Ferdinand's lead singer, Alex Kapranos, a copy of their demo "She's Hearing Voices".
</item 3>

<item 4>
Bluebeard's Castle
Bluebeard's Castle (Hungarian: A kékszakállú herceg vára ; literally: "The Blue-Bearded Duke's Castle") is a one-act opera by Hungarian composer Béla Bartók.

 The libretto was written by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by
Charles Perrault.

 The opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard ("Kékszakállú "), and his new wife Judith ("Judit " );
the two have just eloped and Judith is coming home to Bluebeard's castle for the first time.
</item 4>

<item 5>
Andrew Benjamin
Andrew Benjamin (born 1952, Australia) is an Australian philosopher.

 Currently he holds two academic posts: Distinguished Professor of Philosophy and the Humanities at Kingston University, London and Professor of Philosophy and
Jewish Thought in the Department of Philosophy and the Australian Centre for Jewish Civilization at Monash University, Melbourne, Australia.

 Benjamin first came to critical attention with his writings in continental philosophy, writing articles and editing books on the thinking of Martin Heidegger,
Theodor Adorno, Walter Benjamin, Julia Kristeva and Jean-François Lyotard.

 Benjamin has become involved in the field of architecture, to the extent that he has also taught in various schools of architecture in UK, US and Australia.
</item 5>

<item 6>
Suite, Op. 14 (Bartók)
The Suite, Op. 14, Sz.

 62, BB 70 is a piece for solo piano written by Béla Bartók.

 It was written in February 1916, published in 1918, and debuted by the composer on April 21, 1919, in Budapest.

 The Suite is one of Bartók's most significant works for piano, only comparable with his 1926 Piano Sonata.

 Though much of Bartók's work makes frequent use of Eastern European folk music, this suite is one of the few pieces without melodies of folk origin.

 However, Romanian, Arabic, and North African rhythmic influences can still be found in some movements.

 Originally intending the suite to be a five-movement work, Bartók later decided against the idea and discarded the second movement, the "Andante", which was
published only posthumously in the October 1955 issue of "Új Zenei Szemle" (New Musical Review).
</item 6>

<item 7>
Palace of Music (Miskolc)
The Palace of Music ("Zenepalota") is a building in Bartók square, Miskolc, Hungary.

 It is the building of the Béla Bartók Secondary School and the Béla Bartók Music Institute (a faculty of the University of Miskolc.)

 The Palace was designed by Gyula Waelder in Neo-baroque style and was built between 1926 and 1927.

 The construction was financed from USA loans, just like that of the Hotel Palace in Lillafüred and the Market Hall on Búza tér.
</item 7>

<item 8>
List of string quartets by Béla Bartók
1 and 28 both owe a great deal to Bartók's quartets (; ), György Ligeti, whose two string quartets both owe a great deal to Bartók’s quartets (; ), Bruno
Maderna , George Perle, who credits the Bartók Fourth and Fifth Quartets as precedents for his use of arrays of chords related to one another by different types
of symmetry , Walter Piston (; ), Kim Dzmitrïyevich Tsesakow , Wilfried Westerlinck , Stefan Wolpe, who explained in a public lecture how he had derived ideas
from Bartók’s Fourth Quartet , and Xu Yongsan .
</item 8>

<item 9>
Symphony in C (Bizet)
Soon thereafter, Bizet's first British biographer Douglas Charles Parker (1885–1970) showed the manuscript to the conductor Felix Weingartner, who led the first
performance in Basel, Switzerland, on 26 February 1935.
</item 9>

<item 10>
List of string quartets by Béla Bartók
The Hungarian composer Béla Bartók wrote six string quartets, each for the usual forces of two violins, viola and cello.

 Notable composers who have been influenced by them include Benjamin Britten, particularly in the Sonata in C for Cello and Piano (; ), Elliott Carter, who
refers in the opening of his own First String Quartet to Bartók’s Sixth Quartet , Chen Yi , Edison Denisov, whose Second Quartet is closely related to Bartók’s
Fifth Quartet , Franco Donatoni, who was deeply impressed when he heard a broadcast of Bartók's Fourth Quartet , Robert Fripp, who mentions them as an influence
upon King Crimson , Miloslav Ištvan , György Kurtág, whose Opp.
</item 10>

<item 11>
The Barbarian (song)
"The Barbarian" is the opening track on the eponymous debut album of British progressive rock band Emerson, Lake & Palmer, released in 1970.

 The song is instrumental, and it is the shortest song on the album (4:27).

 Although the composition of "The Barbarian" was attributed to the three band members, it is an arrangement for rock band of Béla Bartók’s 1911 piano piece
"Allegro barbaro".

 Although the original piece is for piano only, the band arranged the song for organ, bass, and drums too.

 The music of the song is aggressive with a hard rock influence.

 Greg Lake used a fuzz box to give his bass a fuller, guitar-like sound.

 The band members didn't give credit to Bartók, thinking that the label would arrange the matter.

 Bartók's family sued ELP for copyright infringement, but eventually, the band gave the credit to Bartók too.

 The song was never included in a compilation album of the band until the album "The Essential Emerson, Lake & Palmer".
</item 11>

<item 12>
Catfish and the Bottlemen
Catfish and the Bottlemen are a British rock band, formed in Llandudno, Wales in 2007.

 Their debut album, "The Balcony", reached number 10 in the UK Albums Chart and achieved Platinum status on 30 December 2016.

 The band have toured in South America, Japan, UK, Europe, North America, and Australia and have featured in a number of festivals including Lollapalooza,
Glastonbury, Latitude, Community festival, Reading and Leeds, T in the Park, Governors Ball and Bonnaroo.

 They won a Brit Award for British Breakthrough act on 24 February 2016.

 On 27 May 2016, they released their second album, "The Ride".
</item 12>

<item 13>
Béla Bartók
Béla Viktor János Bartók ( ; ] ; 25 March 1881 – 26 September 1945) was a Hungarian composer, pianist and an ethnomusicologist.

 He is considered one of the most important composers of the 20th century; he and Liszt are regarded as Hungary's greatest composers .

 Through his collection and analytical study of folk music, he was one of the founders of comparative musicology, which later became ethnomusicology.
</item 13>

<item 14>
Vladimir Ashkenazy
Vladimir Davidovich Ashkenazy (Russian: Влади́мир Дави́дович Ашкена́зи , "Vladimir Davidovich Ashkenazi"; born 6 July 1937) is an internationally recognized
solo pianist, chamber music performer, and conductor.

 He is originally from Russia and has held Icelandic citizenship since 1972.

 He has lived in Switzerland since 1978.

 Ashkenazy has collaborated with well-known orchestras and soloists.

 In addition, he has recorded a large storehouse of classical and romantic works.

 His recordings have earned him five Grammy awards plus Iceland's Order of the Falcon.
</item 14>

<item 15>
List of compositions by Béla Bartók
This aspires to be a complete list of compositions by Béla Bartók.

 The catalogue numbering by András Szőllősy (Sz.)

, László Somfai (BB.)

 and Denijs Dille (DD.)

 are provided, as well as Bartók's own opus numbers.

 Note that Bartók started three times anew with opus numbers, here indicated with "(list 1)", "(list 2)" and "(list 3)" respectively.

 The pieces from the third listing are by far best known; opus lists 1 and 2 are early works.

 The year of composition and instrumentation (including voice) are included.

 See the main article on Béla Bartók for more details.
</item 15>

<item 16>
String Quartet No. 6 (Bartók)
Due to the difficulties of the war, communication between Bartók and Székely was difficult, and the quartet was not premiered until 20 January 1941, when the
Kolisch Quartet, to whom the work is dedicated, gave its premiere at the Town Hall in New York City.
</item 16>

<item 17>
Benjamin Britten
Edward Benjamin Britten, Baron Britten {'1': ", '2': ", '3': ", '4': "} (22 November 1913 – 4 December 1976) was an English composer, conductor and pianist.

 He was a central figure of 20th-century British classical music, with a range of works including opera, other vocal music, orchestral and chamber pieces.

 His best-known works include the opera "Peter Grimes" (1945), the "War Requiem" (1962) and the orchestral showpiece "The Young Person's Guide to the Orchestra"
(1945).
</item 17>

<item 18>
Béla Bartók Music High School
Béla Bartók Music High School (Bartók Béla Zeneművészeti Szakközépiskola) is situated in the Palace of Music (Zenepalota) in Bartók square Miskolc, Hungary.

It is a famous Music school named after the famous Hungarian composer Béla Bartók.

It was founded in 1966.
</item 18>

<item 19>
Zorian Quartet
The Zorian Quartet was an English all-female string quartet ensemble.

 It was founded in 1942 by and named after violinist Olive Zorian.

 It gave the premiere performances of, and made the first recordings of, several compositions for string quartet by English composers, including Benjamin
Britten and Michael Tippett.

 It also gave the premiere English performances of quartets by Ernest Bloch and Béla Bartók.
</item 19>

<item 20>
Senza sangue
Senza sangue (Without blood) an opera in one act by Péter Eötvös with a libretto by Mari Mezei.

 It is based on the second part of the novel of the same name by Alessandro Baricco and is intended to be performed jointly with Béla Bartók's one-act
"Bluebeard's Castle".

 The concert première was given by the Cologne Philharmonic Orchestra on 1 May 2015.

 It was premièred in full on 15 May 2016 at the Festival d'Avignon.

 It is his tenth opera.

 Anne Sofie von Otter, who gave the New York première with the New York Philharmonic, said: "“The piece is not at all easy for the two singers... [It’s] hard to
find the pitch; you have to work it into the voice, unless of course you happen to have perfect pitch, which I don’t."
</item 20>
=== END ITEM id=95ce7100439d10d9 ===

=== ITEM id=270fb8b0ff38b5bd ===
Gold sentences and facts:
Sentence 0: The theory is generally associated with Hirschman . He presented a complete theoretical formulation of the strategy . Underdeveloped countries display common characteristics : low levels of GNI per capita and slow GNI per capita growth , large income inequalities and widespread poverty , low levels of productivity , great dependence on agriculture , a backward industrial structure , a high proportion of consumption and low savings , high rates of population growth and dependency burdens , high unemployment and underemployment , technological backwardness and dualism ( existence of both traditional and modern sectors ) . In a less - developed country , these characteristics lead to scarce resources or inadequate infrastructure to exploit these resources . With a lack of investors and entrepreneurs , cash flows can not be directed into various sectors that influence balanced economic growth .
  Fact 0.0: The theory is generally associated with Hirschman.
  Fact 0.1: Hirschman presented a complete theoretical formulation of the strategy.
  Fact 0.2: Underdeveloped countries display common characteristics.
  Fact 0.3: Underdeveloped countries have low levels of GNI per capita.
  Fact 0.4: Underdeveloped countries have slow GNI per capita growth.
  Fact 0.5: Underdeveloped countries have large income inequalities.
  Fact 0.6: Underdeveloped countries have widespread poverty.
  Fact 0.7: Underdeveloped countries have low levels of productivity.
  Fact 0.8: Underdeveloped countries have great dependence on agriculture.
  Fact 0.9: Underdeveloped countries have a backward industrial structure.
  Fact 0.10: Underdeveloped countries have a high proportion of consumption and low savings.
  Fact 0.11: Underdeveloped countries have high rates of population growth and dependency burdens.
  Fact 0.12: Underdeveloped countries have high unemployment and underemployment.
  Fact 0.13: Underdeveloped countries have technological backwardness.
  Fact 0.14: Underdeveloped countries have dualism, meaning both traditional and modern sectors exist.
  Fact 0.15: In a less-developed country, these characteristics lead to scarce resources or inadequate infrastructure to exploit these resources.
  Fact 0.16: In a less-developed country, a lack of investors and entrepreneurs means cash flows cannot be directed into various sectors that influence balanced economic growth.

Retrieved items:
<item 1>
World population
) Percentage living in poverty Public sector Sen social welfare function Unemployment rate List of international rankings List of top international rankings by
country Lists by country Hierarchy of life Biosphere > Biome > Ecosystem > Biocoenosis > Population > Organism > Organ system > Organ > Tissue > Cell >
Organelle > Biomolecular complex > Macromolecule > Biomolecule Globalization Journals Outline Studies Aspects Alter - globalization Anti-globalization
Counter-hegemonic globalization Cultural globalization Deglobalization Democratic globalization Economic globalization Environmental globalization Financial
globalization Global citizenship education Global governance Global health History of archaic early modern Military globalization Political globalization Trade
globalization Workforce globalization Issues Global Disease Digital divide Labor arbitrage Population Warming Water crisis Other Brain drain reverse Climate
change Climate justice Development aid Economic inequality Endangered languages Fair trade Forced migration Human rights Illicit financial flows Invasive
species Investor - state disputes New international division of labour North -- South divide Offshoring Race to the bottom pollution havens Transnational crime
McDonaldization Westernization American imperialism British Empire World war Theories Capital accumulation Dependency Development Earth system Fiscal localism
Modernization ecological history of Primitive accumulation Social change World history World - systems Notable scholars Samir Amin Arjun Appadurai K.
</item 1>

<item 2>
Economy of India
Essays in Macro-Economic History , Oxford University Press , ISBN 978 - 0 - 19 - 922721 - 1 , p. 382 , table A. 7 Jump up ^ Panagariya 2008 , pp. 31 -- 32 Jump
up ^ Panagariya 2008 , p. 24 Jump up ^ Staley , Sam ( 2006 ) . `` The Rise and Fall of Indian Socialism : Why India embraced economic reform '' . Reason .
Retrieved 17 January 2011 . Jump up ^ Data Source : Tables of Prof. Angus Maddison ( 2010 ) . The per capita GDP over various years and population data can be
downloaded in a spreadsheet from here . Jump up ^ The 2015 estimate is retrieved from the International Monetary Fund . ^ Jump up to : Das , Gurcharan ( 2002 )
. India Unbound . Anchor Books . pp. 167 -- 174 . ISBN 978 - 0 - 385 - 72074 - 8 . Jump up ^ Datt & Sundharam 2009 , pp.
</item 2>

<item 3>
Strategy of unbalanced growth
These investments create a new imbalance , requiring another balancing investment . One sector will always grow faster than another , so the need for unbalanced
growth will continue as investments must complement existing imbalance . Hirschman states `` If the economy is to be kept moving ahead , the task of development
policy is to maintain tensions , disproportions and disequilibrium '' . This situation exists for all societies , developed or underdeveloped . Complementarity
( edit ) Complementarity is a situation where increased production of one good or service builds up demand for the second good or service . When the second
product is privately produced , this demand will lead to imports or higher domestic production of the second product , as it will be in the interests of the
producers to do so . Otherwise , the increased demand takes the form of political pressure . This is the case for such public services such as law and order ,
education , water and electricity that can not reasonably be imported . Induced investment ( edit ) Complementarity allows investment in one industry or sector
to encourage investment in others . This concept of induced investment is like a multiplier , because each investment triggers a series of subsequent events .
</item 3>

<item 4>
Strategy of unbalanced growth
( hide ) Development Economics : Partial Theories of Development Dual - sector model Big push model Critical minimum effort theory Ragnar Nurkse 's balanced
growth theory Strategy of unbalanced growth Social dualism Technological dualism Fei -- Ranis model of economic growth Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Strategy_of_unbalanced_growth&oldid=838124154 '' Categories : Economic growth Hidden categories : Wikipedia articles
that are incomprehensible from August 2016 All Wikipedia articles that are incomprehensible Articles lacking in - text citations from January 2012 All articles
lacking in - text citations All articles with unsourced statements Articles with unsourced statements from February 2013 Wikipedia articles needing
clarification from February 2013 Articles with unsourced statements from March 2012 All articles with specifically marked weasel - worded phrases Articles with
specifically marked weasel - worded phrases from February 2013 Talk Contents About Wikipedia Deutsch Français 中文 Edit links This page was last edited on 25
April 2018 , at 02 : 21 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 4>

<item 5>
Economy of India
Jump up ^ Datt & Sundharam 2009 , pp. 185 -- 187 Jump up ^ Cameron , John ; Ndhlovu , P Tidings ( September 2001 ) . `` Cultural Influences on Economic Thought
in India : Resistance to diffusion of neo-classical economics and the principles of Hinduism '' ( PDF ) . Economic Issues . 6 ( 2 ) . Archived from the original
( PDF ) on 23 August 2006 . Retrieved 17 January 2011 . Jump up ^ Roy , Subroto ( 22 September 1998 ) . `` Milton Friedman on the Nehru / Mahalanobis Plan '' .
India Policy Institute . Retrieved 16 July 2005 . Jump up ^ Panagariya 2008 , pp. 6 -- 7 Jump up ^ Tripathi , Salil ( 13 June 2006 ) . `` Escaping the ' Hindu
rate of growth ' '' . The Guardian . London . Retrieved 25 November 2010 . Jump up ^ Datt & Sundharam 2009 , pp.
</item 5>

<item 6>
Strategy of unbalanced growth
Investment should be made in those projects that have the greatest total number of linkages . Projects with many linkages will vary from country to country ;
knowledge about project linkages can be obtained through input and output studies . Most underdeveloped economies are primarily agrarian . Agriculture is
typically at a primitive stage and hence possesses few linkages , as most output goes for consumption or exports . Therefore , it is said that underdeveloped
countries are lacking in interdependence and linkages . An example of an industry that has excellent forward and backward linkages is the steel industry .
Backward linkages include coal and iron ore mining . Forward linkages include items such as canned goods . While this industry has strong linkages , it is not a
good leading sector . Any industry that has a high capital / output ratio and causes significant costs to other businesses has the potential to hurt the
developing economy more than it helps it . A better leading sector would be the beer industry . Linkages and last industries ( edit ) The development of an
economy using the unbalanced method depends on the linkages between sectors . Hirschman suggests that the best strategy is induced industrialization .
</item 6>

<item 7>
Strategy of unbalanced growth
11 , No. 2 ( Jun. , 1959 ) , pp. 167 -- 190 Notes ( edit ) References ( edit ) Hirschman , Albert O . `` The Strategy of Economic Development , '' in Agarwal ,
A.N. and Singh , S.P. ( eds ) , Accelerating Investment in Developing Economies ( London Oxford Press , 1969 ) Thirwall , A.P. Growth and Development : With
special reference to developing economies ( London : Macmillian Press ltd ... , sixth edition . 1999 ) , pp237 -- 242 . Scitovsky , Tibor . Papers on welfare
and Growth ( London George Allen and Unwin ltd ... 1965 ) Refer to 5th paper entitled `` Growth -- Balanced and Unbalanced '' . Nath , S.K. , `` Balanced Growth
. '' in Livingstone ( ed ) , Economic Policy for Development ( Harmodworth , Middlesex : Penguin Books ltd. 1971 ) Han Singer , `` The Concept of Balanced
Growth and Economic Development ; Theory and Facts , '' University of Texas Conference on Economic Development , April 1958 .
</item 7>

<item 8>
Strategy of unbalanced growth
Strategy of unbalanced growth - Wikipedia Strategy of unbalanced growth Jump to : navigation , search This article may be incomprehensible or very hard to
understand . In particular , it uses both very general statements which are not further clarified or contextualized , and technical jargon that is not explained
. Please help by rewording it if the intended meaning can be determined . The talk page may have details . ( August 2016 ) ( Learn how and when to remove this
template message ) This article includes a list of references , related reading or external links , but its sources remain unclear because it lacks inline
citations . Please help to improve this article by introducing more precise citations . ( January 2012 ) ( Learn how and when to remove this template message )
Unbalanced growth is a natural path of economic development . Situations that countries are in at any one point in time reflect their previous investment
decisions and development . Accordingly , at any point in time desirable investment programs that are not balanced investment packages may still advance welfare
. Unbalanced investment can complement or correct existing imbalances . Once such an investment is made , a new imbalance is likely to appear , requiring
further compensating investments .
</item 8>

<item 9>
Strategy of unbalanced growth
The services provided should be subject to public control . The services can not be imported . The investment needed to provide services should be characterized
by some unevenness as well as by high capital output ratio . Development via capital imbalances ( edit ) The strategy of unbalanced growth has been discussed
within the frameworks of development through shortage of SOC and development through excess of SOC . In the first case , the country invests in direct
productive activities ( DPA ) . Direct productive activity increases demand for SOC , inducing investment . In the second case , SOC expands , which reduces the
cost of services , inducing investment in DPA . The cost of producing any unit of output of DPA is inversely proportional to SOC . The economy 's major
objective is to attain increasing output of DPA . One of the paradoxes of development is that poor countries can not afford to be economical . According to
Hirschman , resources are not scarce per se , but the ability to employ those resources may be lacking . To explain unbalanced growth , Hirschman assumes that
the country invests in either DPA or SOC .
</item 9>

<item 10>
History of capitalism
After the abandonment of the Bretton Woods system in 1971 , and the strict state control of foreign exchange rates , the total value of transactions in foreign
exchange was estimated to be at least twenty times greater than that of all foreign movements of goods and services ( EB ) . The internationalization of finance
, which some see as beyond the reach of state control , combined with the growing ease with which large corporations have been able to relocate their operations
to low - wage states , has posed the question of the ' eclipse ' of state sovereignty , arising from the growing ' globalization ' of capital . While economists
generally agree about the size of global income inequality , there is a general disagreement about the recent direction of change of it . In cases such as China
, where income inequality is clearly growing it is also evident that overall economic growth has rapidly increased with capitalist reforms . The book The
Improving State of the World , published by the libertarian think tank Cato Institute , argues that economic growth since the Industrial Revolution has been
very strong and that factors such as adequate nutrition , life expectancy , infant mortality , literacy , prevalence of child labor , education , and available
free time have improved greatly .
</item 10>

<item 11>
Strategy of unbalanced growth
Creating last industries first can create loyalty toward foreign products and distrust of domestic products and their quality . Banks may get used to extending
credit for shorter , smaller capital requirements . Disadvantages ( edit ) Disadvantages of the last industry strategy include inhibition of domestic production
as domestic demand grows . This is because industrialists who work with imported material will often be hostile to the establishment of domestic industries ,
because domestic goods are of lower quality , the number of domestic suppliers is small , downstream competition may intensify once inputs are available
domestically and competitors may be able to locate closer to the upstream suppliers . Last / first may accustom domestic consumers to imported goods , making it
harder for local producers to find customers . Further , financing may be easier for import - based business . Further reading ( edit ) Hirschman , Albert O. (
1958 ) . The Strategy of Economic Development . New Haven , Conn. : Yale University Press . ISBN 0 - 300 - 00559 - 8 Streeten , Paul ( 1959 ) Unbalanced Growth
, Oxford Economic Papers New Series , Vol. 11 , No. 2 ( Jun.
</item 11>

<item 12>
Strategy of unbalanced growth
In a less - developed country , these characteristics lead to scarce resources or inadequate infrastructure to exploit these resources . With a lack of
investors and entrepreneurs , cash flows can not be directed into various sectors that influence balanced economic growth . Hirschman contends that deliberate
unbalancing of the economy according to the strategy is the best method of development and if the economy is to be kept moving ahead , the task of development
policy is to maintain tension , disproportions and disequilibrium . Balanced growth should not be the goal but rather the maintenance of existing imbalances ,
which can be seen from profit and losses . Therefore , the sequence that leads away from equilibrium is precisely an ideal pattern for development . Unequal
development of various sectors often generates conditions for rapid development . More - developed industries provide undeveloped industries an incentive to
grow . Hence , development of underdeveloped countries should be based on this strategy . The path of unbalanced growth is described by three phases :
Complementary Induced investment External economies Singer believed that desirable investment programs always exist within a country that represent unbalanced
investment to complement the existing imbalance . These investments create a new imbalance , requiring another balancing investment .
</item 12>

<item 13>
Strategy of unbalanced growth
Paul Streeten , `` Unbalanced Growth . '' Economic Integration , Sythoff , Leiden ( Netherlands ) , 1961 . Reprinted in A.N. Agarwala and S.P. Singh , ( eds . )
, Accelerating Investment in Developing Economies ( London : Oxford University Press , 1969 ) .
</item 13>

<item 14>
Strategy of unbalanced growth
Hirschman suggests that the best strategy is induced industrialization . This type of development will create more backward and forward linkages and should be
the first step taken . Industries that transform semi-manufactured goods into goods needed by final demand are called `` last industries '' or `` enclave import
industries '' . In underdeveloped countries , industrialization takes place through such industries , through plants that add final touches to unfinished
imported products . Examples are metal fabricating industries , pharmaceutical laboratories and assembly and mixing plants . Such industries have many
advantages , as they often require the smaller amounts of capital available in such economies and without having to rely on unreliable domestic producers .
Therefore , underdeveloped countries set up such `` last industries '' first . These industries create long chains of backward linkages . Colombia , Brazil and
Mexico are examples of countries that followed this path . Protection and subsidy of import - replacing industries should come , but at a later stage . The Last
Industry Strategy has disadvantages . It can slow the creation of domestic production . Industrialists who have begun working with imports may not accept
domestic alternative products that reduce demand for their output .
</item 14>

<item 15>
Economy of India
179 Jump up ^ Kumar 2005 , p. 519 Jump up ^ Irfan Habib , Dharma Kumar , Tapan Raychaudhuri ( 1987 ) . The Cambridge Economic History of India ( PDF ) . 1 .
Cambridge University Press . p. 165 . CS1 maint : Multiple names : authors list ( link ) Jump up ^ Kumar 2005 , pp. 520 -- 521 Jump up ^ Roy 2006 , pp. 22 -- 24
Jump up ^ Parthasarathi , Prasannan ( 2011 ) , Why Europe Grew Rich and Asia Did Not : Global Economic Divergence , 1600 -- 1850 , Cambridge University Press ,
p. 45 , ISBN 978 - 1 - 139 - 49889 - 0 Jump up ^ Angus Maddison ( 2007 ) . The World Economy Volume 1 : A Millennial Perspective Volume 2 : Historical
Statistics . Academic Foundation . p. 260 . Jump up ^ Maddison , Angus ( 2007 ) , Contours of the World Economy , 1 -- 2030 AD .
</item 15>

<item 16>
Economy of India
83 -- 85 . Jump up ^ Paul Bairoch ( 1995 ) . Economics and World History : Myths and Paradoxes . University of Chicago Press . pp. 95 -- 104 . Jump up ^ Chris
Jochnick , Fraser A. Preston ( 2006 ) , Sovereign Debt at the Crossroads : Challenges and Proposals for Resolving the Third World Debt Crisis , pages 86 - 87 ,
Oxford University Press ^ Jump up to : Parthasarathi , Prasannan ( 2011 ) , Why Europe Grew Rich and Asia Did Not : Global Economic Divergence , 1600 -- 1850 ,
Cambridge University Press , pp. 38 -- 45 , ISBN 978 - 1 - 139 - 49889 - 0 Jump up ^ Kumar 2005 , p. 422 Jump up ^ Maddison , Angus ( 2003 ) : Development
Centre Studies The World Economy Historical Statistics : Historical Statistics , OECD Publishing , ISBN 9264104143 , page 261 Jump up ^ James Cypher ( 2014 ) .
The Process of Economic Development . Routledge .
</item 16>

<item 17>
Economy of India
45 -- 46 Jump up ^ Panagariya 2008 , pp. 164 -- 165 Jump up ^ Sachs , D. Jeffrey ; Bajpai , Nirupam ; Ramiah , Ananthi ( 2002 ) . `` Understanding Regional
Economic Growth in India '' ( PDF ) . Working paper 88 . Harvard University . Archived from the original ( PDF ) on 1 July 2007 . Jump up ^ Kurian , N.J. ``
Regional disparities in india '' . Planning Commission of India . Retrieved 6 August 2005 . ^ Jump up to : Datt & Ravallion ( 2011 ) , Has India 's economic
growth become more pro-poor in the wake of economic reforms ? , The World Bank Economic Review , 25 ( 2 ) , pp 157 - 189 Jump up ^ Tripathi , Sabyasachi (
December 2013 ) , Has urban economic growth in Post-Reform India been pro-poor between 1993 - 94 and 2009 - 10 ? Indian Council for Research on International
Economic Relations , MPRA Paper No.
</item 17>

<item 18>
Strategy of unbalanced growth
Convergence occurs as the output of external economies diminishes at each step . Growth sequences tend to move towards convergence or divergence and the policy
is usually concerned with preventing rapid convergence and promoting the possibility of divergence . External economies ( edit ) New projects often appropriate
external economies created by preceding ventures and create external economies that may be utilized by subsequent ones . Sometimes the project undertaken
creates external economies , causing private profit to fall short of what is socially desirable . The reverse is also possible . Some ventures have a larger
input of external economies than the output . Therefore , Hirschman says , `` the projects that fall into this category must be net beneficiaries of external
economies '' . Social Overhead capital ( edit ) Social Overhead Capital ( SOC ) is defined as basic services without which primary , secondary and tertiary
productive activities can not function . In a narrow sense , Social Overhead Capital is defined to include transportation and electricity , while in a wider
sense , it includes all public services , including law and order and education . Criteria for classifying an asset as Social Overhead Capital include : The
services provided by the activity should facilitate a great variety of economic activities . The services provided should be subject to public control .
</item 18>

<item 19>
Strategy of unbalanced growth
Therefore , growth need not take place in a balanced way . Supporters of the unbalanced growth doctrine include Albert O. Hirschman , Hans Singer , Paul
Streeten , Marcus Fleming , Prof. Rostov and J. Sheehan . Contents ( hide ) 1 Introduction 2 Complementarity 3 Induced investment 4 External economies 5 Social
Overhead Capital 6 Development via capital imbalances 7 Backward and forward linkages 8 Linkages and last industries 8.1 Disadvantages 9 Further reading 10
Notes 11 References Introduction ( edit ) The theory is generally associated with Hirschman . He presented a complete theoretical formulation of the strategy .
Underdeveloped countries display common characteristics : low levels of GNI per capita and slow GNI per capita growth , large income inequalities and widespread
poverty , low levels of productivity , great dependence on agriculture , a backward industrial structure , a high proportion of consumption and low savings ,
high rates of population growth and dependency burdens , high unemployment and underemployment , technological backwardness and dualism ( existence of both
traditional and modern sectors ) .
</item 19>

<item 20>
Strategy of unbalanced growth
Both paths set up incentives and an evaluation of their respective efficiency depends on the strengths of entrepreneurial motivations and the response to public
pressure of the authorities responsible for SOC . The major characteristic of the two paths of development is that they yield excess dividends . SOC built ahead
of demand creates this demand by making a country more attractive to DPA investors . DPA that outpaces SOC development , creates demand to expand SOC . Balanced
growth of DPA and SOC is not achievable in underdeveloped countries , nor it is not a desirable policy , as it does not set up the incentives and the pressure
that make for this dividend of induced investment decisions . Backward and forward linkages ( edit ) Hirschman introduces the concept of backward and forward
linkages . A forward linkage is created when investment in a particular project encourages investment in subsequent stages of production . A backward linkage is
created when a project encourages investment in facilities that enable the project to succeed . Normally , projects create both forward and backward linkages .
Investment should be made in those projects that have the greatest total number of linkages .
</item 20>
=== END ITEM id=270fb8b0ff38b5bd ===

=== ITEM id=a8f9c43aa979aa31 ===
Gold sentences and facts:
Sentence 0:  The ground was home to the Boston Reds, that played in the Players' League in 1890 and the American Association in 1891.
  Fact 0.0: The ground was home to the Boston Reds.
  Fact 0.1: The Boston Reds played in the Players' League in 1890.
  Fact 0.2: The Boston Reds played in the American Association in 1891.
Sentence 1:  It is home to the Port of Boston, a major shipping facility in the northeastern United States.
  Fact 1.0: The ground is home to the Port of Boston.
  Fact 1.1: The Port of Boston is a major shipping facility.
  Fact 1.2: The Port of Boston is in the northeastern United States.

Retrieved items:
<item 1>
The Sports Museum
The Sports Museum (also known as The Sports Museum of New England) is a non-profit museum currently located in the TD Garden in Boston, Massachusetts.

 The museum was founded in 1977 in nearby Cambridge, Massachusetts before eventually moving to Boston to the Garden, which has been home to Celtics and Bruins
for twenty years.

 The museum's exhibits focus on the history of various sports in the Boston area, including the Boston Bruins, Boston Celtics, Boston Red Sox, New England
Patriots, Boston Marathon, New England Revolution, boxing, college sports, and others.

 The museum features diverse sports memorabilia, curiosities, and life-size sculptures of Bobby Orr, Larry Bird, Carl Yastrzemski and Ted Williams by Rhode
Island sculptor Armand LaMontagne.

 The museum is normally open daily between 10 AM and 4 PM, but may close when an event or game is scheduled in the Garden.

 It is located on a subway stop.
</item 1>

<item 2>
Sports Legends Museum at Camden Yards
Sports Legends Museum at Camden Yards was a non-profit sports museum in Baltimore, Maryland, United States, owned and operated by the Babe Ruth Birthplace &
Museum.

 It opened on May 14, 2005, with the daughter of celebrated baseball player Babe Ruth in attendance.

 After ten years of operation the museum closed abruptly on October 12, 2015 after failing to reach an agreement with the Maryland Stadium Authority for the
continued use of Camden Station.

 The 22000 sqft museum was adjacent to the main gate of Oriole Park at Camden Yards and has artifacts and interactive exhibits profiling Maryland’s sports
history.

 Exhibits included such area teams as the Baltimore Orioles, Baltimore Ravens, Baltimore Colts, Maryland Terrapins, Baltimore Elite Giants, Baltimore Black Sox,
and the Baltimore Blast.
</item 2>

<item 3>
Braves Field
Braves Field was a baseball park in the Northeastern United States, located in Boston, Massachusetts.

 Today the site is home to Nickerson Field on the campus of Boston University.

 The stadium was home of the Boston Braves of the National League from 1915–1952, prior to the Braves' move to Milwaukee in 1953.

 The stadium hosted the 1936 Major League Baseball All-Star Game and Braves home games during the 1948 World Series.

 The Boston Red Sox used Braves Field for their home games in the 1915 and 1916 World Series since the stadium had a larger seating capacity than Fenway Park.

 Braves Field was the site of Babe Ruth's final season, playing for the Braves in 1935.

 From 1929 to 1932, the Boston Red Sox played select regular season games periodically at Braves Field.

 On May 1, 1926, Braves Field hosted the longest baseball game in history – 26 Innings.

 The game ended in a 1–1 tie.
</item 3>

<item 4>
Speedway Motorsports
Speedway Motorsports, Inc. (SMI) is an American corporation that owns and manages racing facilities that host NASCAR, IndyCar Series, NHRA, World of Outlaws and
other motor racing series.

 The company's headquarters are located at Charlotte Motor Speedway, in the suburbs of Charlotte, NC.

 SMI owns nine racing facilities with a combined seating capacity of approximately 885,000.

 In addition to operating racetracks, SMI owns Performance Racing Network (PRN), U.S. Legends Cars International, and co-owns Motorsports Authentics.
</item 4>

<item 5>
New Rochelle Harbor (Long Island Sound)
New Rochelle Harbor is the name of a harbor located along Long Island Sound in the city of New Rochelle in Westchester County, New York.

 The Davenport Neck peninsula off the mainland divides New Rochelle's waterfront into two bays; the westerly referred to as New Rochelle Harbor and the easterly
as Echo Bay.
</item 5>

<item 6>
New Roc City
New Roc City, also known as New Rochelle Center, is an entertainment, retail and residential complex in the Downtown section of the city of New Rochelle in
Westchester County, New York.

 It is located at 33 LeCount Place, between Main Street North and Main Street South.

 The center was built on the site of the former New Rochelle Mall which closed in 1992.
</item 6>

<item 7>
TD Garden
TD Garden, often called Boston Garden and "The Garden", is a multi-purpose arena in Boston, Massachusetts.

 It is named after its sponsor, TD Bank, a subsidiary of Canada's Toronto-Dominion Bank.

 It opened in 1995 as a replacement for the original Boston Garden and has been known as Shawmut Center, FleetCenter, and TD Banknorth Garden.

 The arena is located directly above the MBTA's North Station.
</item 7>

<item 8>
Scusset Beach State Reservation
Scusset Beach State Reservation is a state-operated, public recreation area located in the town of Sandwich in Barnstable County, Massachusetts, at the east end
of the Cape Cod Canal on land formerly part of Sagamore Hill Military Reservation.

 In addition to its beach and campgrounds, prominent features of the park include Sagamore Hill, a one-time Native American meeting ground and site of World War
II coastal fortifications, and a 3000 ft stone jetty that separates the canal and beach.

 Unlike most of Sandwich, this section of the town is on the mainland side of the Cape Cod Canal.

 The state park is managed by the Massachusetts Department of Conservation and Recreation under a lease agreement with the U.S. Army Corps of Engineers.
</item 8>

<item 9>
West Street District
The West Street District is a historic district on West Street in Boston, Massachusetts, one of the city's "ladder districts" that runs between Tremont Street
and Washington Street in the Downtown Crossing commercial/retail area.

 The district includes four buildings located near the corner of Tremont and West Streets, all built in the early 20th century.

 The two buildings at 148-150 Tremont Street were once occupied by Chandler and Company, an exclusive department store.

 Number 148 is a Renaissance Revival structure built as an office building in 1912, and number 150 was built in 1903 to house the Oliver Ditson Company, a music
publisher.

 The Fabyan building at 26-30 West Street was designed by Coolidge, Shepley, Bulfinch & Abbott, and built in 1926.

 The Schraffts Building at 16-24 West Street was built in 1922, and housed a flagship candy store and restaurant for more than fifty years.
</item 9>

<item 10>
Fisher Hill Reservoir
The Fisher Hill Reservoir and Gatehouse are a historic element of the public water supply for the Greater Boston area.

 The reservoir was located on Fisher Road between Hyslop and Channing Roads in Brookline, Massachusetts, and is now the site of Fisher Hill Reservoir Park.

 It was built in 1886-87 as an early component of the Boston Water Board's expansion of its high service system.

 The gatehouse may have been designed by Arthur Vinal, who also designed the high pumping station at Chestnut Hill Reservoir.

 It is a two-story Richardsonian Romanesque structure, with its first floor finished in stone and its second in brick.

 Brownstone trim is used on the windows and corner quoins, and the voussoirs which form the arches on the first floor.

 There are pipes to the reservoir and down to Chestnut Hill, and gates for controlling access to local the distribution network.

 The building was taken out of service in the 1950s.
</item 10>

<item 11>
New Bedford Bay Sox
Miller was succeeded as manager prior to the 2015 season by Westport, MA native and former Boston Red Sox draft pick Kyle Fernandes.

 Fernandes has led the Bay Sox to back-to-back postseason appearances in his two seasons as manager, most recently losing in a three-game series to the eventual
NECBL Champions the Mystic Schooners.
</item 11>

<item 12>
Camden Yards Sports Complex
The Camden Yards Sports Complex is located in the center of Baltimore, Maryland.

 The complex is composed of multiple buildings and stadiums including Oriole Park at Camden Yards and M&T Bank Stadium.

 The two stadiums are home to the Baltimore Orioles of Major League Baseball and the Baltimore Ravens of the National Football League.

 The complex still houses the recently closed Sports Legends Museum at Camden Yards (a non-profit museum featuring Maryland sports teams).

 Along with the Sports Legends Museum, the Babe Ruth Birthplace and Museum is located approximately two blocks from the main entrance of Camden Yards at Eutaw
Street.

 Geppi's Entertainment Museum is also located in Camden Station, atop the Sports Legends at Camden Yards.

 The complex is more than museums and stadiums.

 It is a location for community events such as the Dew Tour's Panasonic Open in June 2007 and 2008, the Baltimore Marathon, and the African American Festival
which is held every year.
</item 12>

<item 13>
Congress Street Grounds
Congress Street Grounds is a former baseball ground located in Boston, Massachusetts.

 The ballpark, as the name implies, was along Congress Street, near the intersection of Thompson Place, and not far from the Fort Point Channel on South Boston
Flats, a newly filled in piece of land on Boston Harbor.

 The ground was home to the Boston Reds, that played in the Players' League in 1890 and the American Association in 1891.
</item 13>

<item 14>
New Bedford Bay Sox
The New Bedford Bay Sox are a baseball team that plays in the New England Collegiate Baseball League, a collegiate summer baseball league located in the
northeastern United States region of New England.

 The team is located in New Bedford, Massachusetts.

 New Bedford's Paul Walsh Field serves as the home field of the Bay Sox.

 Th NECBL's players use wooden bats, as opposed to aluminum, and are college baseball players recruited from the top intercollegiate baseball programs in the
United States.

 The franchise has appeared in league finals four times in their history, all as the Torrington Twisters (1997, 1998, 2003, 2006), and have twice played host to
the NECBL All-Star Game as the Twisters (1998, 2008).

 Pat and Beth O'Connor, owners of Little Fenway and Little Wrigley joined the ownership team of the New Bedford Bay Sox in October, 2011, and signed a 3-year
lease to play at Paul Walsh Field.

 In November 2011, former MLB player Rick Miller was announced as the 2012 Bay Sox manager.
</item 14>

<item 15>
Newark Bay
Newark Bay is a tidal bay at the confluence of the Passaic and Hackensack Rivers in northeastern New Jersey.

 It is home to the Port Newark-Elizabeth Marine Terminal, the largest container shipping facility in Port of New York and New Jersey, the third largest and one
of the busiest in the United States.

 An estuary, it is periodically dredged to accommodate ocean-going ships.
</item 15>

<item 16>
Boston Harbor
Boston Harbor is a natural harbor and estuary of Massachusetts Bay, and is located adjacent to the city of Boston, Massachusetts.

 It is home to the Port of Boston, a major shipping facility in the northeastern United States.
</item 16>

<item 17>
Fanattic Sports Museum
Fanattic Sports Museum (FSM) is a sports museum, dedicated to various types of sports and located in Ecospace Business Park, New Town, Kolkata, India.

 Established in January 2017, FSM is known as the first sports museum in Kolkata as well as in West Bengal.
</item 17>

<item 18>
Transportation in Boston
The Boston transportation system includes roadway, subway, regional rail, air, and sea options for passenger and freight transit in Boston, Massachusetts.

 The Massachusetts Port Authority (Massport) operates the Port of Boston, which includes a container shipping facility in South Boston, and Logan International
Airport, in East Boston.

 The Massachusetts Bay Transportation Authority (MBTA) operates bus, subway, short distance rail, and water ferry passenger services throughout the city and
region.

 Amtrak operates passenger rail service to and from major northeastern cities.

 A major bus terminal at South Station is served by varied intercity bus companies.

 The city is bisected by major highways I-90 and I-93, the intersection of which has undergone a major renovation, nicknamed the Big Dig.
</item 18>

<item 19>
Deering Oaks
Deering Oaks is a 55 acre public park in Portland, Maine, which has a baseball diamond, tennis courts, a playground, and a pond.

 It is located west of downtown Portland and is bordered by Deering Avenue on the west, Forest Avenue on the east, Park Avenue to the south and Interstate 295
to the north.

 State Street bisects the park.

 Access is from State Street, Deering Avenue, or Park Avenue.

 The Portland Farmers Market is located on the Park Avenue side of the park.

 The park is listed on the National Register of Historic Places.
</item 19>

<item 20>
Lowell Power Canal System and Pawtucket Gatehouse
The Lowell Power Canal System is the largest power canal system in the United States, at 5.6 miles in length.

 The system's estimated output is 10,000 horsepower, operating six major canals on two levels, controlled by numerous gates.

 The system was begun in the 1790s, beginning its life as a transportation canal called the Pawtucket Canal, which was constructed to get logs from New
Hampshire down the Merrimack River to shipbuilding centers at Newburyport, Massachusetts, bypassing the 30-plus-foot drop of the Pawtucket Falls.
</item 20>
=== END ITEM id=a8f9c43aa979aa31 ===
