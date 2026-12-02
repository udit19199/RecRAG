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

=== ITEM id=899f58d8d94a350a ===
Gold sentences and facts:
Sentence 0: Terri Kathleen Nunn (born June 26, 1961), is an American singer and actress.
  Fact 0.0: Terri Kathleen Nunn was born June 26, 1961.
  Fact 0.1: Terri Kathleen Nunn is an American singer.
  Fact 0.2: Terri Kathleen Nunn is an American actress.
Sentence 1: Sonya Scarlet (born 2 April 1980) is the singer and lyricist of the Italian extreme gothic metal band Theatres des Vampires.
  Fact 1.0: Sonya Scarlet was born 2 April 1980.
  Fact 1.1: Sonya Scarlet is the singer of the Italian extreme gothic metal band Theatres des Vampires.
  Fact 1.2: Sonya Scarlet is the lyricist of the Italian extreme gothic metal band Theatres des Vampires.

Retrieved items:
<item 1>
Young and Wild (album)
Young and Wild is a compilation by Cherie & Marie Currie.

 This album has all 10 original tracks from Messin' with the Boys, six songs from Beauty's Only Skin Deep, three songs Cherie Currie sang with The Runaways, and
one new track co-written by Marie Currie, "Longer Than Forever".

 "Longer Than Forever" was the B side of the single "Since You Been Gone".
</item 1>

<item 2>
Cherie Currie
Cherie Ann Currie (born November 30, 1959) is an American musician (instrumentalist, singer, songwriter), actress and artist.

 Currie was the lead vocalist of the Runaways, a rock band from Los Angeles, in the mid-to-late 1970s.

 After the Runaways, she became a solo artist.

 Then she teamed up with her identical twin sister, Marie Currie, and released an album with her.

 They released a duet "Since You Been Gone" which charted number 95 on US charts.

 Their band was called Cherie and Marie Currie.

 She is also well known for her role in the movie "Foxes".
</item 2>

<item 3>
Briana Corrigan
Briana Corrigan (born 30 May 1965) is a Northern Irish singer.

 She was the first female singer for The Beautiful South, from 1988 to 1992.
</item 3>

<item 4>
Saffron (singer)
Samantha Marie Sprackling (born 3 June 1968, Lagos, Nigeria) more commonly known as Saffron, is a singer, songwriter, actress and the lead singer of the
electronica band Republica.

 She also performed in London's "Starlight Express" for two years, appeared in the music video for the Chesney Hawkes hit, "The One and Only", and as a dancer
in the music video for N-Joi's single, "Mindflux".
</item 4>

<item 5>
Drew Sidora
Drew Sidora Jordan (born May 1, 1985), better known by her stage name Drew Sidora, is an American actress and singer known for her recurring role as Chantel in
the Disney Channel Original Series "That's So Raven", also as Lucille "Lucy" Avila in the 2006 movie "Step Up" and starred as Tionne Watkins in the VH1 TLC
biographical film "".

 She is also known for portraying a fictionalized version of herself on the BET comedy-drama television series "The Game".
</item 5>

<item 6>
Sonya Yoncheva
Sonya Yoncheva (Bulgarian: Соня Йончева, born 25 December 1981) is a Bulgarian operatic soprano.
</item 6>

<item 7>
Berlin (band)
Berlin is an American new wave band.

 The group was formed in Orange County in 1979 by John Crawford (bass guitar).

 Band members included Crawford, Terri Nunn (vocals), David Diamond (keyboards), Ric Olsen (guitar), Matt Reid (keyboards) and Rod Learned (drums).

 The band gained mainstream-commercial success in the early 1980s with singles including "The Metro", "Sex (I'm A..

.)

", "No More Words" and then in the mid 1980s with the chart-topping single "Take My Breath Away" from the 1986 film "Top Gun".
</item 7>

<item 8>
Marie Currie
Marie Michelle Currie (born November 30, 1959) is an American singer, songwriter, actress, and artist.

 Currie is best known for playing in a band with her identical twin Cherie Currie called Cherie & Marie Currie.

 Their song "Since You Been Gone" charted at number 95 on the US charts.

 Marie played Singing Maid Marie in "The Rosebud Beach Hotel" and is now a popular multi-media sculptress and artist.
</item 8>

<item 9>
Tempestt Bledsoe
Tempestt Bledsoe (born August 1, 1973) is an American actress.

 She is best known for her childhood role as Vanessa Huxtable, the fourth child of Cliff and Clair Huxtable on the long-running NBC sitcom "The Cosby Show"
(1984–92).

 In December 2010, it was announced that Bledsoe would be the host of "Clean House" on the Style Network, replacing long-time host Niecy Nash.

 From September 2012 to February 2013, she was one of the stars of the NBC TV sitcom "Guys with Kids", portraying Marny.
</item 9>

<item 10>
Strawberry Saroyan
Strawberry Saroyan (born 1970) is a journalist and author.

 The daughter of Aram Saroyan and granddaughter of playwright William Saroyan and actress Carol Matthau, she spent her childhood in Bolinas, California.

 She has a sister named Cream.

 She writes for the New York Times Style section and is the author of "".
</item 10>

<item 11>
Rachel Willis-Sørensen
Rachel Willis-Sørensen (born 1984) is an American operatic soprano.

 She was a winner of the Metropolitan Opera National Council Auditions in 2010.

 In 2014, she won first prize, the Birgit Nilsson Prize, and the Zarzuela Prize of the Operalia competition.

 Other awards include first place in the 2009 Eleanor McCollum Competition for Young Singers in Houston and the 2010 Sara Tucker Grant from the Richard Tucker
Music Foundation.
</item 11>

<item 12>
Kim Tae-yeon
Kim Tae-yeon (born March 9, 1989), referred to as Taeyeon, is a South Korean singer.

 She had been a trainee at S.M. Entertainment's Starlight Academy during her middle school years before debuting as a member of the agency's girl group, Girls'
Generation, in 2007.

 Since then, she has risen to prominence due to the group's success on the Asian music scene and further participated in the agency's projects Girls'
Generation-TTS and SM the Ballad.

 Aside from group activities, she has also recorded songs for various television dramas and movies.
</item 12>

<item 13>
Kim Tae-yeon discography
Kim Tae-yeon, better known by the mononym Taeyeon, is a South Korean singer.

 Her discography consists of one studio album, two extended plays (EPs), twenty singles (including four as featured artist), and three promotional singles.

 She debuted as a member of South Korean girl group Girls' Generation in August 2007 and initially gained some popularity as a singer upon recording soundtrack
songs "If" for "Hong Gil Dong" and "Can You Hear Me" for "Beethoven Virus" (2008).

 She subsequently established herself as one of the most renowned vocalist on the South Korean music scene with further soundtrack recordings, notably "I Love
You" for "" (2010), "Missing You like Crazy" for "The King 2 Hearts", "Closer" for "To the Beautiful You" (2012), and "And One" for "That Winter, the Wind
Blows" (2013), all of which managed to enter the top ten of South Korea's Gaon Digital Chart.
</item 13>

<item 14>
Moment of Truth (Terri Nunn album)
Moment of Truth is the début and sole solo album from American singer and actress Terri Nunn, best known as lead singer of the American New Wave/Synthpop band
Berlin.
</item 14>

<item 15>
Terri Nunn
Terri Kathleen Nunn (born June 26, 1961), is an American singer and actress.

 She is best known as the lead vocalist of the new wave/synthpop band Berlin.
</item 15>

<item 16>
Sarra Manning
Sarra Manning is a writer from England.

 She attended the University of Sussex and took up an English with Media Studies degree.

 She became a freelance writer after submitting her work to "Melody Maker".

 She worked as the entertainment editor for five years of the now-defunct teen magazine "J-17".

 Manning was the editor of "Elle Girl" (UK edition), then re-launched "What To Wear" magazine for the BBC and has worked on UK magazines such as "Bliss" and
"The Face".

 She's contributed to "ELLE", "Seventeen", "The Guardian" and "Details" and is a contributing editor to "ELLE UK" and writes regularly for "Grazia", "Red" and
"Stella", as well as consulting for a number of British magazine publishers.

 She has been dubbed the "teen queen extraordinaire" following the release of her hit teen fiction book "Guitar Girl", and the popular "Diary of a Crush"
trilogy.

 Her first adult novel, "Unsticky" was published by Headline in 2009.
</item 16>

<item 17>
Information (Berlin album)
Information is the first album by Berlin, released in 1980 by Vinyl Records.

 It was recorded during the period when Terri Nunn had temporarily left the band to pursue an acting career and Virginia Macolino performed the lead vocals.

 Several songs were written by previous lead singer Toni Childs who went solo prior to the album's release.
</item 17>

<item 18>
Norine Burgess
Norine Burgess is a Canadian singer.

 She is a graduate of the University of Calgary and the University of Toronto’s Opera School, mezzo-soprano.

 She received additional training as a member of the Canadian Opera Company (COC) Ensemble where she appeared in Electra, Suor Angelica, Lulu and Der
Rosenkavalier.

 Ms. Burgess also performed Le Nozze di Figaro(Cherubino), Ariadne auf Naxos (Dryad), La Traviata(Flora) and Die Zauberflöte (Second Lady) with the COC.

 Additional operatic successes include Le Nozze di Figaro (Cherubino) and Carmen (Mercedes) with the Vancouver Opera, Fenena in Nabucco with Manitoba Opera,
Albert Herring (Nancy) with the Calgary Opera and many appearances with the Edmonton Opera.
</item 18>

<item 19>
Sonya Scarlet
Sonya Scarlet (born 2 April 1980) is the singer and lyricist of the Italian extreme gothic metal band Theatres des Vampires.
</item 19>

<item 20>
Park So-yeon (singer)
Park So-yeon (born October 5, 1987), better known mononymously as Soyeon, is a South Korean singer and actress.

 She is best known as the former main vocalist and member of South Korean girl group T-ara.
</item 20>
=== END ITEM id=899f58d8d94a350a ===

=== ITEM id=f050c0260adfd41a ===
Gold sentences and facts:
Sentence 0:  He is the main vocalist of the boy group Highlight.
  Fact 0.0: The person described is the main vocalist of the boy group Highlight.
Sentence 1:  She had been a trainee at S.M. Entertainment's Starlight Academy during her middle school years before debuting as a member of the agency's girl group, Girls' Generation, in 2007.
  Fact 1.0: The person described was a trainee at S.M. Entertainment's Starlight Academy during her middle school years.
  Fact 1.1: The person described debuted as a member of Girls' Generation, the girl group of S.M. Entertainment, in 2007.
  Fact 1.2: The person described debuted in Girls' Generation after her trainee years.

Retrieved items:
<item 1>
Kim Dong-jun
Kim Dong-jun (hangul: 김동준; hanja: 金桐俊; born February 11, 1992) is a South Korean singer and actor.

 He is a member of the South Korean boyband and its sub-group ZE:A Five and ZE:A J.
</item 1>

<item 2>
Super Junior
Super Junior (Korean: 슈퍼주니어 ; "Syupeo Junieo"), also known as simply SJ or SUJU, is a South Korean boy band.

 Formed in 2005 by producer Lee Soo-man of S.M. Entertainment, the group comprised a total of thirteen members at its peak.

 Super Junior originally debuted with twelve members, consisting of leader Leeteuk, Heechul, Hangeng, Yesung, Kangin, Shindong, Sungmin, Eunhyuk, Siwon,
Donghae, Ryeowook and Kibum.

 Kyuhyun joined the group in 2006.
</item 2>

<item 3>
Kim Tae-yeon (actress)
Kim Tae-yeon (born January 3, 1976) is a South Korean actress.

 She began her entertainment career as a model, winning Model Line's 40th Fashion Model contest in 1996 and the Pantene Model contest sponsored by Ford Models
in 2000.

 Kim made her film debut in the highly controversial film "Lies" in 1999.
</item 3>

<item 4>
The First Collage
The First Collage is the debut and first EP by Yang Yo-seob, released on November 26, 2012.
</item 4>

<item 5>
Kim Tae-yeon discography
Apart from soundtrack recordings, Taeyeon has also recorded duets with other artists, most notably "Like a Star" with The One and "Different" with Kim Bum-soo,
which peaked at numbers one and two on the Gaon Digital Chart, respectively.
</item 5>

<item 6>
Rain (Taeyeon song)
"Rain" is a song by South Korean singer Kim Tae-yeon, a member of the South Korean girl group Girls' Generation.

 It was released digitally by S.M. Entertainment on February 3, 2016.
</item 6>

<item 7>
Highlight (band)
Highlight (Korean: 하이라이트 ) is a South Korean boy band formerly known as Beast (Korean: 비스트).

 The band consists of five members: Yoon Doo-joon, Yong Jun-hyung, Yang Yo-seob, Lee Gi-kwang, and Son Dong-woon.

 Original member Jang Hyun-seung officially left the group in April 2016.

 Later that year, the five remaining members moved labels from Cube Entertainment to Around Us Entertainment and subsequently changed their name to Highlight in
2017.
</item 7>

<item 8>
Eunhyuk
Lee Hyuk-jae (born April 4, 1986), better known by his stage name Eunhyuk, is a South Korean singer-songwriter and actor.

 He is a member of the South Korean boy group Super Junior and their subgroups, Super Junior-T and Super Junior-H.

 In 2011, he joined Super Junior's Mandopop subgroup, Super Junior-M and the duo Donghae & Eunhyuk; active in China and Japan respectively.
</item 8>

<item 9>
List of songs written by Super Junior
Super Junior (Korean: 슈퍼주니어 ; "Syupeo Junieo") is a South Korean boy band.

 Formed in 2005 by producer Lee Soo-man of S.M. Entertainment, the group comprised a total of thirteen members at its peak.

 Super Junior originally debuted with twelve members, consisting of leader Leeteuk, Heechul, Hangeng, Yesung, Kangin, Shindong, Sungmin, Eunhyuk, Siwon,
Donghae, Ryeowook and Kibum.

 Kyuhyun joined the group in 2006.
</item 9>

<item 10>
Graph query row:
person: Yang Yo-seob
music_group: Highlight
</item 10>

<item 11>
Park So-yeon (singer)
Park So-yeon (born October 5, 1987), better known mononymously as Soyeon, is a South Korean singer and actress.

 She is best known as the former main vocalist and member of South Korean girl group T-ara.
</item 11>

<item 12>
Yang Yo-seob discography
The discography of South Korean singer-songwriter, musical actor Yang Yo-seob consists of one extended play and two singles.
</item 12>

<item 13>
As One (musical duo)
As One () is a South Korean R&B duo consisting of Korean-American singers Lee Min-young (known as Lee Min) and Chae Da-hee (known as Crystal).

 They are signed to record label Brand New Music.
</item 13>

<item 14>
Yang Yo-seob
Yang Yo-seob (born January 5, 1990), more commonly known as Yoseob, is a South Korean singer and musical actor.

 He is the main vocalist of the boy group Highlight.
</item 14>

<item 15>
Toshi (musician)
Toshimitsu Deyama (出山利三 , Deyama Toshimitsu , born October 10, 1965 in Tateyama, Chiba) , known exclusively by his stage name Toshi, is a Japanese singer and
songwriter.

 He is best known as the lead vocalist and a co-founder of the heavy metal band X Japan, which disbanded in 1997.

 Toshi then went on to have an extensive solo career.

 In 2007, X Japan reunited and began an ongoing world tour in 2010.

 His distinctive, impassioned tenor vocals have been compared to those of Steve Perry.
</item 15>

<item 16>
Around Us Entertainment
Around Us Entertainment is a South Korean independent entertainment company established by Yoon Doo-joon, Yang Yo-seob, Yong Jun-hyung, Lee Gi-kwang, Son
Dong-woon from boy group Highlight, formerly known as BEAST, after leaving their former label Cube Entertainment.
</item 16>

<item 17>
Kim Tae-yeon
Kim Tae-yeon (born March 9, 1989), referred to as Taeyeon, is a South Korean singer.

 She had been a trainee at S.M. Entertainment's Starlight Academy during her middle school years before debuting as a member of the agency's girl group, Girls'
Generation, in 2007.

 Since then, she has risen to prominence due to the group's success on the Asian music scene and further participated in the agency's projects Girls'
Generation-TTS and SM the Ballad.

 Aside from group activities, she has also recorded songs for various television dramas and movies.
</item 17>

<item 18>
List of Super Junior concert tours
Super Junior (Korean: 슈퍼주니어 ; "Syupeo Junieo") is a South Korean boy band.

 Formed in 2005 by producer Lee Soo-man of S.M. Entertainment, the group comprised a total of thirteen members at its peak.

 Super Junior originally debuted with twelve members, consisting of leader Leeteuk, Heechul, Hangeng, Yesung, Kangin, Shindong, Sungmin, Eunhyuk, Siwon,
Donghae, Ryeowook and Kibum.

 Kyuhyun joined the group in 2006.
</item 18>

<item 19>
Graph query row:
person: Kim Tae-yeon
music_group: Girls' Generation
</item 19>

<item 20>
Kim Tae-yeon discography
Kim Tae-yeon, better known by the mononym Taeyeon, is a South Korean singer.

 Her discography consists of one studio album, two extended plays (EPs), twenty singles (including four as featured artist), and three promotional singles.

 She debuted as a member of South Korean girl group Girls' Generation in August 2007 and initially gained some popularity as a singer upon recording soundtrack
songs "If" for "Hong Gil Dong" and "Can You Hear Me" for "Beethoven Virus" (2008).

 She subsequently established herself as one of the most renowned vocalist on the South Korean music scene with further soundtrack recordings, notably "I Love
You" for "" (2010), "Missing You like Crazy" for "The King 2 Hearts", "Closer" for "To the Beautiful You" (2012), and "And One" for "That Winter, the Wind
Blows" (2013), all of which managed to enter the top ten of South Korea's Gaon Digital Chart.
</item 20>
=== END ITEM id=f050c0260adfd41a ===

=== ITEM id=51c6d63c84f82043 ===
Gold sentences and facts:
Sentence 0: When following the western side of the African coastline from the equator , however , the Cape of Good Hope marks the point where a ship begins to travel more eastward than southward . Thus , the first modern rounding of the cape in 1488 by Portuguese explorer Bartolomeu Dias was a milestone in the attempts by the Portuguese to establish direct trade relations with the Far East ( although Herodotus mentioned a claim that the Phoenicians had done so far earlier ) . Dias called the cape Cabo das Tormentas ( `` Cape of Storms '' ; Dutch : Stormkaap ) , which was the original name of the `` Cape of Good Hope '' .
  Fact 0.0: When following the western side of the African coastline from the equator, the Cape of Good Hope marks the point where a ship begins to travel more eastward than southward.
  Fact 0.1: Portuguese explorer Bartolomeu Dias made the first modern rounding of the Cape of Good Hope in 1488.
  Fact 0.2: The 1488 rounding of the cape by Bartolomeu Dias was a milestone in the attempts by the Portuguese to establish direct trade relations with the Far East.
  Fact 0.3: Herodotus mentioned a claim that the Phoenicians had rounded the cape far earlier.
  Fact 0.4: Bartolomeu Dias called the cape Cabo das Tormentas.
  Fact 0.5: Cabo das Tormentas means 'Cape of Storms' in English.
  Fact 0.6: The Dutch name for Cabo das Tormentas is Stormkaap.
  Fact 0.7: Cabo das Tormentas was the original name of the Cape of Good Hope.

Retrieved items:
<item 1>
Cape of Good Hope
In the Early Modern Era , the first European to reach the cape was the Portuguese explorer Bartolomeu Dias on 12 March 1488 , who named it the `` Cape of Storms
'' ( Cabo das Tormentas ) . It was later renamed by John II of Portugal as `` Cape of Good Hope '' ( Cabo da Boa Esperança ) because of the great optimism
engendered by the opening of a sea route to India and the East . The land around the cape was home to the Khoikhoi people when the Dutch first settled there in
1652 . The Khoikhoi had arrived in these parts about fifteen hundred years before . They were called Hottentots by the Dutch , a term that has now come to be
regarded as pejorative . Dutch colonial administrator Jan van Riebeeck established a resupply camp for the Dutch East India Company some 50 km north of the cape
in Table Bay on 6 April 1652 and this eventually developed into Cape Town . Supplies of fresh food were vital on the long journey around Africa and Cape Town
became known as `` The Tavern of the Seas '' .
</item 1>

<item 2>
Graph query row:
person: Bartolomeu Dias
relationship: PARTICIPATED_IN
connected_entity: first modern rounding of the cape
date: 1488
role: None
fact: None
context: None
</item 2>

<item 3>
Cape of Good Hope
As one of the great capes of the South Atlantic Ocean , the Cape of Good Hope has long been of special significance to sailors , many of whom refer to it simply
as `` the Cape '' . It is a waypoint on the Cape Route and the clipper route followed by clipper ships to the Far East and Australia , and still followed by
several offshore yacht races . The term Cape of Good Hope is also used in three other ways : It is a section of the Table Mountain National Park , within which
the cape of the same name , as well as Cape Point , falls . Prior to its incorporation into the national park , this section constituted the Cape Point Nature
Reserve . It was the name of the early Cape Colony established by the Dutch in 1652 , on the Cape Peninsula . Just before the Union of South Africa was formed ,
the term referred to the entire region that in 1910 was to become the Cape of Good Hope Province ( usually shortened to the Cape Province ) .
</item 3>

<item 4>
Trade winds
They also learned that to reach South Africa , they needed to go far out in the ocean , head for Brazil , and around 30 ° S go east again . Following the
African coast southbound means upwind in the Southern hemisphere . In the Pacific ocean , the full wind circulation , which included both the trade wind
easterlies and higher - latitude Westerlies , was unknown to Europeans until Andres de Urdaneta 's voyage in 1565 . The captain of a sailing ship seeks a course
along which the winds can be expected to blow in the direction of travel . During the Age of Sail , the pattern of prevailing winds made various points of the
globe easy or difficult to access , and therefore had a direct effect on European empire - building and thus on modern political geography . For example ,
Manila galleons could not sail into the wind at all . By the 18th century the importance of the trade winds to England 's merchant fleet for crossing the
Atlantic Ocean had led both the general public and etymologists to identify the name with a later meaning of ' trade ' , `` ( foreign ) commerce '' .
</item 4>

<item 5>
Cape of Good Hope
They can navigate without a compass , because they have an astrologer , who stands on the side and , with an astrolabe in hand , gives orders to the navigator
`` . ( Text from the Fra Mauro map , 09 - P25 . ) Fra Mauro explained that he obtained the information from `` a trustworthy source '' , who traveled with the
expedition , possibly the Venetian explorer Niccolò da Conti who happened to be in Calicut , India at the time the expedition left : `` What is more , I have
spoken with a person worthy of trust , who says that he sailed in an Indian ship caught in the fury of a tempest for 40 days out in the Sea of India , beyond
the Cape of Soffala and the Green Islands towards west - southwest ; and according to the astrologers who act as their guides , they had advanced almost 2,000
miles . Thus one can believe and confirm what is said by both these and those , and that they had therefore sailed 4,000 miles '' .
</item 5>

<item 6>
Mayflower
This ship was partly owned by John Vassall and was outfitted for Queen Elizabeth in 1588 , during the time of the Spanish Armada , a war for which Vassall
outfitted several ships . However , there are no records of Vassall 's Mayflower after 1594 . The identity of Captain Jones 's Mayflower is based on records of
the time of her home port , her tonnage ( est. 180 -- 200 tons ) , and the master 's name in 1620 in order to avoid confusion with the many other Mayflower
ships . Records dating from August 1609 first note Christopher Jones as master and part owner of the Mayflower when his ship was chartered for a voyage from
London to Trondheim in Norway and back to London . The ship lost an anchor on her return , due to bad weather , and made short delivery of her cargo of herrings
. Litigation resulted , and this was still proceeding in 1612 . Christopher Jones is described in a document of January 1611 as being `` of Harwich '' , and his
ship is called the Mayflower of Harwich ( in the county of Essex ) .
</item 6>

<item 7>
Cape of Good Hope
Unsourced material may be challenged and removed . ( January 2011 ) ( Learn how and when to remove this template message ) The Cape of Good Hope ; looking
towards the west , from the coastal cliffs above Cape Point , overlooking Dias beach The Cape of Good Hope ( Afrikaans : Kaap die Goeie Hoop ( ˌkɑːp di ˌχujə
ˈɦʊəp ) , Dutch : Kaap de Goede Hoop ( ˌkaːb də ˌɣudə ˈɦoːp ) ( listen ) , Portuguese : Cabo da Boa Esperança ( ˈkabu dɐ ˈboɐ ʃpɨˈɾɐ̃sɐ ) ) is a rocky headland
on the Atlantic coast of the Cape Peninsula , South Africa . A common misconception is that the Cape of Good Hope is the southern tip of Africa . This
misconception was based on the misbelief that the Cape was the dividing point between the Atlantic and Indian Oceans .
</item 7>

<item 8>
South Pole
Fyodorov Krenkel NP - 36 NP - 37 Sedov Badygin Wiese USS Nautilus USS Skate Plaisted Herbert NS Arktika Barneo Arktika 2007 Mir submersibles Sagalevich
Chilingarov Iceland Greenland Pytheas Brendan Papar Vikings Naddodd Svavarsson Arnarson Norse colonization of the Americas Ulfsson Galti Erik the Red Christian
IV 's expeditions J. Hall Cunningham Lindenov C. Richardson Danish colonization Egede Scoresby Jason Nansen Sverdrup Peary Rasmussen Northwest Passage Northern
Canada Cabot G. Corte - Real M. Corte - Real Frobisher Gilbert Davis Hudson Discovery Bylot Baffin Munk I. Fyodorov Gvozdev HMS Resolution J. Cook HMS Discovery
Clerke Mackenzie Kotzebue J. Ross HMS Griper Parry HMS Hecla Lyon HMS Fury Hoppner Crozier J.C.
</item 8>

<item 9>
Cape of Good Hope
Contents ( hide ) 1 History 2 Geography 3 Fauna 3.1 Chacma baboons 4 Flora 5 Legends 6 See also 7 References 8 External links History ( edit ) Eudoxus of
Cyzicus ( / ˈjuːdəksəs / ; Greek : Εὔδοξος , Eúdoxos ; fl . c. 130 BC ) was a Greek navigator for Ptolemy VIII , king of the Hellenistic Ptolemaic dynasty in
Egypt , who found the wreck of a ship in the Indian Ocean that appeared to have come from Gades ( today 's Cádiz in Spain ) , rounding the Cape . When Eudoxus
was returning from his second voyage to India the wind forced him south of the Gulf of Aden and down the coast of Africa for some distance . Somewhere along the
coast of East Africa , he found the remains of the ship .
</item 9>

<item 10>
Cape of Good Hope
Legends ( edit ) The Cape of Good Hope is the legendary home of The Flying Dutchman . Crewed by tormented and damned ghostly sailors , it is doomed forever to
beat its way through the adjacent waters without ever succeeding in rounding the headland . Adamastor is a Greek - type mythological character invented by the
Portuguese poet Luís de Camões in his epic poem Os Lusíadas ( first printed in 1572 ) , as a symbol of the forces of nature Portuguese navigators had to
overcome during their discoveries and more specifically of the dangers Portuguese sailors faced when trying to round the Cape of Storms . See also ( edit ) Cape
Peninsula Cape Horn , its South American counterpart Cape Point Western Cape History of Cape Colony Simon 's Town Postage stamps and postal history of the Cape
of Good Hope References ( edit ) Jump up ^ Every word in isolation ( ˌkaːp də ˌɣudə ˈɦoːp ) . Jump up ^ `` Cape of Good Hope , South Africa - 360 ° Aerial
Panoramas '' . Jump up ^ The first circumnavigation of Africa .
</item 10>

<item 11>
Cape of Good Hope
Somewhere along the coast of East Africa , he found the remains of the ship . Due to its appearance and the story told by the natives , Eudoxus concluded that
the ship was from Gades and had sailed anti-clockwise around Africa , passing the Cape and entering the Indian Ocean . This inspired him to repeat the voyage
and attempt a circumnavigation of the continent . Organising the expedition on his own account he set sail from Gades and began to work down the African coast .
The difficulties were too great , however , and he was obliged to return to Europe . After this failure he again set out to circumnavigate Africa . His eventual
fate is unknown . Although some , such as Pliny , claimed that Eudoxus did achieve his goal , the most probable conclusion is that he perished on the journey .
In the 1450 Fra Mauro map , the Indian Ocean is depicted as connected to the Atlantic .
</item 11>

<item 12>
Cape of Good Hope
Jump up ^ The first circumnavigation of Africa . livius.org Jump up ^ Sarah Mytton Maury ( 1848 ) . Englishwoman In America . p. 33 . Jump up ^ Along the
Clipper Way , Francis Chichester ; page 78 . Hodder & Stoughton , 1966 . ISBN 0 - 340 - 00191 - 7 Jump up ^ Map of the Park , showing the Cape of Good Hope
section ( retrieved 27 March 2010 ) . Jump up ^ Tozer , Henry F. ( 1997 ) . History of Ancient Geography . Biblo & Tannen . pp. 189 -- 190 . ISBN 0 - 8196 -
0138 - 1 . ; online at Google Books Jump up ^ Tozer , Henry F. ( 1997 ) . History of Ancient Geography . Biblo & Tannen . pp. xxiii . ISBN 0 - 8196 - 0138 - 1 .
; online at Google Books Jump up ^ Marco Polo , p.
</item 12>

<item 13>
Mayflower
In addition , he had also transported hats , hemp , Spanish salt , hops , and vinegar to Norway , and may have taken the Mayflower whaling in the North Atlantic
in the Greenland area . She had traveled to Mediterranean ports , being then owned by Christopher Nichols , Robert Child , Thomas Short , and Christopher Jones
, the ship 's master . In 1620 , Jones and Robert Child still owned their quarter shares in the ship , and it was from them that Thomas Weston chartered her in
the summer of 1620 to undertake the Pilgrim voyage . Weston had a significant role in the Mayflower voyage , due to his membership in the Company of Merchant
Adventurers , and he eventually traveled to the Plymouth Colony himself . There were 26 vessels bearing the same name as the Pilgrim ship in the Port Books of
England in the reign of James I ( 1603 -- 1625 ) , and the reason for this popularity of the name has never been found . One particular Mayflower that has
caused historical confusion is a Mayflower erroneously identified as one of the 1620 Pilgrims .
</item 13>

<item 14>
Cape of Good Hope
Fra Mauro puts the following inscription by the southern tip of Africa , which he names the `` Cape of Diab '' , describing the exploration by a ship from the
East around 1420 : Detail of the Fra Mauro Map describing the construction of the junks that navigate in the Indian Ocean . `` Around 1420 a ship , or junk ,
from India crossed the Sea of India towards the Island of Men and the Island of Women , off Cape Diab , between the Green Islands and the shadows . It sailed
for 40 days in a south - westerly direction without ever finding anything other than wind and water . According to these people themselves , the ship went some
2,000 miles ahead until - once favourable conditions came to an end - it turned round and sailed back to Cape Diab in 70 days '' . `` The ships called junks (
lit . `` Zonchi '' ) that navigate these seas carry four masts or more , some of which can be raised or lowered , and have 40 to 60 cabins for the merchants and
only one tiller .
</item 14>

<item 15>
South Pole
Exploration ( edit ) See also : History of Antarctica , List of Antarctic expeditions , Heroic Age of Antarctic Exploration , and Farthest South Pre-1900 ( edit
) In 1820 , several expeditions claimed to have been the first to have sighted Antarctica , with the very first being the Russian expedition led by Faddey
Bellingshausen and Mikhail Lazarev . The first landing was probably just over a year later when American Captain John Davis , a sealer , set foot on the ice .
The basic geography of the Antarctic coastline was not understood until the mid-to - late 19th century . American naval officer Charles Wilkes claimed (
correctly ) that Antarctica was a new continent , basing the claim on his exploration in 1839 -- 40 , while James Clark Ross , in his expedition of 1839 -- 43 ,
hoped that he might be able to sail all the way to the South Pole . ( He was unsuccessful . ) 1900 -- 1950 ( edit ) Amundsen 's party at the South Pole ,
December 1911 .
</item 15>

<item 16>
Cape of Good Hope
Contemporary scientific knowledge instead states the southernmost point of Africa is Cape Agulhas about 150 kilometres ( 90 mi ) to the east - southeast . The
currents of the two oceans meet at the point where the warm - water Agulhas current meets the cold water Benguela current and turns back on itself . That
oceanic meeting point fluctuates between Cape Agulhas and Cape Point ( about 1.2 kilometres ( 0.75 mi ) east of the Cape of Good Hope ) . When following the
western side of the African coastline from the equator , however , the Cape of Good Hope marks the point where a ship begins to travel more eastward than
southward . Thus , the first modern rounding of the cape in 1488 by Portuguese explorer Bartolomeu Dias was a milestone in the attempts by the Portuguese to
establish direct trade relations with the Far East ( although Herodotus mentioned a claim that the Phoenicians had done so far earlier ) . Dias called the cape
Cabo das Tormentas ( `` Cape of Storms '' ; Dutch : Stormkaap ) , which was the original name of the `` Cape of Good Hope '' .
</item 16>

<item 17>
Sub-Saharan Africa
Monomotapa was a medieval kingdom ( c. 1250 -- 1629 ) , which existed between the Zambezi and Limpopo rivers of Southern Africa in the territory of modern - day
Zimbabwe and Mozambique . Its old capital was located at Great Zimbabwe . In 1487 , Bartolomeu Dias became the first European to reach the southernmost tip of
Africa . In 1652 , a victualling station was established at the Cape of Good Hope by Jan van Riebeeck on behalf of the Dutch East India Company . For most of
the 17th and 18th centuries , the slowly expanding settlement was a Dutch possession . Great Britain seized the Cape of Good Hope area in 1795 , ostensibly to
prevent it from falling into the hands of the French but also to use Cape Town in particular as a stop on the route to Australia and India . It was later
returned to the Dutch in 1803 , but soon afterwards the Dutch East India Company declared bankruptcy , and the British annexed the Cape Colony in 1806 . The
Zulu Kingdom was a Southern African tribal state in what is now KwaZulu - Natal in southeastern South Africa .
</item 17>

<item 18>
Cape of Good Hope
It remained a British colony until being incorporated into the independent Union of South Africa in 1910 ( now known as the Republic of South Africa ) . The
Portuguese government erected two navigational beacons , Dias Cross and Gama Cross , to commemorate Vasco da Gama and Bartolomeu Dias as explorers who as
mentioned were the first explorers to reach the cape . When lined up , the crosses point to Whittle Rock ( 34 ° 21 ′ 24.63 '' S 18 ° 28 ′ 26.36 '' E ﻿ / ﻿
34.3568417 ° S 18.4739889 ° E ﻿ / - 34.3568417 ; 18.4739889 ) , a large , permanently submerged shipping hazard in False Bay . Two other beacons in Simon 's
Town provide the intersection . Geography ( edit ) Sign at the Cape of Good Hope The Cape of Good Hope is at the southern tip of the Cape Peninsula , about 2.3
kilometres ( 1.4 mi ) west and a little south of Cape Point on the south - east corner .
</item 18>

<item 19>
Cape of Good Hope
Fra Mauro also comments that the account of the expedition , together with the relation by Strabo of the travels of Eudoxus of Cyzicus from Arabia to Gibraltar
through the southern Ocean in Antiquity , led him to believe that the Indian Ocean was not a closed sea and that Africa could be circumnavigated by her southern
end ( Text from Fra Mauro map , 11 , G2 ) . This knowledge , together with the map depiction of the African continent , probably encouraged the Portuguese to
intensify their effort to round the tip of Africa . Map showing the Cape Peninsula , illustrating the position of the Cape of Good Hope . The main mountains and
their peaks , including Table Mountain , and its relation to the City of Cape Town are shown . Map of the Cape of Good Hope and Cape Agulhas the southernmost
point of Africa . Main article : Cape Colony Reproduction of the Cross of Vasco da Gama at the Cape of Good Hope .
</item 19>

<item 20>
Mayflower
His piloting career began in England about 1609 . In early 1611 , he was pilot of a 300 - ton ship on his first New World voyage , with a three - ship convoy
sailing from London to the new settlement of Jamestown in Virginia . Two other ships were in that convoy , and the three ships brought 300 new settlers to
Jamestown , going first to the Caribbean islands of Dominica and Nevis . While in Jamestown , Clark piloted ships in the area carrying various stores . During
that time , he was taken prisoner in a confrontation with the Spanish ; he was taken to Havana and held for two years , then transferred to Spain where he was
in custody for five years . In 1616 , he was finally freed in a prisoner exchange with England . In 1618 , he was back in Jamestown as pilot of the ship Falcon
. Shortly after his return to England , he was hired as pilot for the Mayflower in 1620 . Masters Mate : Robert Coppin , Pilot . Coppin had prior New World
experience ; he previously hunted whales in Newfoundland and sailed the coast of New England .
</item 20>
=== END ITEM id=51c6d63c84f82043 ===

=== ITEM id=1e8ac7937ed6c4b0 ===
Gold sentences and facts:
Sentence 0:  Programming is simulcast on WANH (91.5 FM) in Meredith, serving the Lakes Region.
  Fact 0.0: Programming is simulcast on WANH (91.5 FM).
  Fact 0.1: WANH (91.5 FM) is located in Meredith.
  Fact 0.2: WANH serves the Lakes Region.
Sentence 1:  The area comprises all of Belknap County, the southern portion of Carroll County, the eastern portion of Grafton County, and the northern portions of Strafford County and Merrimack County.
  Fact 1.0: The area comprises all of Belknap County.
  Fact 1.1: The area comprises the southern portion of Carroll County.
  Fact 1.2: The area comprises the eastern portion of Grafton County.
  Fact 1.3: The area comprises the northern portion of Strafford County.
  Fact 1.4: The area comprises the northern portion of Merrimack County.

Retrieved items:
<item 1>
Spectrum News Rochester and Buffalo are Charter-owned 24-hour regional news channels covering Rochester/Finger Lakes and Buffalo/Western New York; Buffalo also
supplies Jamestown’s mixed-content Cable 8 News feed. Milwaukee’s WDJT-TV is a Weigel-owned CBS station in a four-station group. Chicago’s Fox-owned WFLD is
paired with WPWR-TV. Jacksonville’s Tegna-owned NBC affiliate WTLV and ABC affiliate WJXX share studios and form a duopoly
</item 1>

<item 2>
KWCH-DT
KWCH-DT, virtual channel 12 (UHF digital channel 19), is a CBS-affiliated television station serving Wichita, Kansas, United States that is licensed to
Hutchinson.

 The station is owned by Gray Television, as part of a duopoly with CW affiliate KSCW-DT (channel 33); Gray also operates Univision affiliate KDCU-DT (channel
31) under a joint sales agreement with owner Entravision Communications Corporation.

 KWCH and KSCW share studio facilities and KDCU's master control operations are located on 37th Street in northeast Wichita; KWCH maintains transmitter
facilities located in rural northeastern Reno County (south-southeast of Buhler).
</item 2>

<item 3>
KRBT
KRBT (1340 AM) is a radio station broadcasting a sports format.

 Licensed to Eveleth, Minnesota, United States, the station serves the Iron Range area.

 The station is currently owned by Range Broadcasting, Inc., and features programming from the Red Zone Radio Network.

 Originally a stand alone music station with call letters WEVE, then a simulcast music station with WEVE-FM, the station changed it's call letters to KRBT for
"Range's Best Talk" in June of 1998 and discontinued simulcast with WEVE-FM to become a talk station.

 The format change to sports/talk was made following the death of previous owner, Lew Latto, Iron Range Broadcasting, Inc.

 President on August, 24 2011 and subsequent sale to Red Rock Radio in March 2012, and has been retained by the new owner as of July 2017, Range Broadcasting,
Inc.
</item 3>

<item 4>
Lakes Region (New Hampshire)
The Lakes Region of New Hampshire is the mid-state region surrounding Lake Winnipesaukee, Winnisquam Lake, Squam Lake, and Newfound Lake.

 The area comprises all of Belknap County, the southern portion of Carroll County, the eastern portion of Grafton County, and the northern portions of Strafford
County and Merrimack County.

 The largest municipality is the city of Laconia.
</item 4>

<item 5>
KVKI-FM
KVKI-FM (96.5 FM) is a radio station broadcasting an adult contemporary music format.

 Licensed to Shreveport, Louisiana, United States, the station serves the Shreveport area.

 The station is currently owned by Townsquare Media.

 Its studios are shared with its other five sister stations in West Shreveport (one mile west of Shreveport Regional Airport), and the transmitter is in
Blanchard, Louisiana.

 The call letters were originally KBCL, and later became religious station KEPT, before the call letters were changed to KVKI to be similar to the call letters
of the popular KVIL radio station in Dallas, Texas.
</item 5>

<item 6>
KRBT (1340 AM, Eveleth, MN), owned by Range Broadcasting, airs Red Zone sports programming; formerly WEVE, it became talk radio in 1998 and sports/talk after
ownership changes in 2011–12. KWXL-LP (98.7 FM, Tucson), Tucson Unified School District’s high-school variety/news station, serves Pueblo students. KQIP-LP
(107.1 FM, Chico), owned by Calvary Chapel, broadcasts Bible
</item 6>

<item 7>
WLMR
WLMR (1450 AM) is a radio station broadcasting a religious format.

 Licensed to Chattanooga, Tennessee, USA, the station serves the Chattanooga area.

 The station is currently owned by Wilkins Communications Network, Inc. and features programming from USA Radio Network.

 In the early 1980s, the station was automated and played country music from studios in a strip mall on Brainerd Rd.

 It was also Chattanooga's first talk radio station when it held the WZRA call letters.

 WZRA was the first home of Jeff Styles, and also featured well known personalities such as Kelly McCoy and Robert T. Nash.
</item 7>

<item 8>
KLIK
KLIK (1240 AM), branding as Newstalk 1240, is a radio station broadcasting a News Talk Information format.

 Licensed to Jefferson City, Missouri, United States, the station serves the Columbia, Missouri area.

 The station is currently owned by Cumulus Media and features programing from ABC Radio and Westwood One.

 KLIK also operates a local news operation with sister station KFRU (1400 AM in Columbia, Missouri).

 From 1954 until September 8, 1999, KLIK was located at 950 AM, transmitting with a daytime power of 5000 watts and a nighttime power of 500 watts (directional)
from a four tower array about 3.2 miles south of Jefferson City.

 Early owners of KLIK broadcast a varied format of news and talk programs including music programs of middle of the road, top 40, adult contemporary and country
music as 95 KLIK.

 For many years, KLIK and KJFF as the two largest regional radio stations (the most powerful AM and FM station in the region) dominated radio listenership in
cumulative market share in the Columbia-Jeff City Market of Central Missouri.
</item 8>

<item 9>
KSCW-DT
KSCW-DT, virtual channel 33 (VHF digital channel 12), is a CW-affiliated television station licensed to Wichita, Kansas, United States.

 The station is owned by Gray Television, as part of a duopoly with CBS affiliate KWCH-DT (channel 12); Gray also operates Univision affiliate KDCU-DT (channel
31) under a joint sales agreement with owner Entravision Communications Corporation.

 KSCW and KWCH share studio facilities and KDCU's master control operations are located on East 37th Street North in northeastern Wichita; KSCW maintains
transmitter facilities located in rural northeastern Reno County (due south of Buhler).
</item 9>

<item 10>
KHSL-TV
KHSL-TV, virtual channel 12 (UHF digital channel 43) is a CBS-affiliated television station located in Chico, California, United States, that also serves
Redding.

 The station is owned by Heartland Media as part of a duopoly with NBC affiliate KNVN (channel 24), which is owned by Maxair Media but operated by Heartland
through a local marketing agreement.

 The two stations share studios at the corner of Eaton Road and Silverbell Road on the northwest side of Chico, while its transmitter is located along Cohasset
Road in rural Butte County northwest of Paradise.
</item 10>

<item 11>
- **KHSL-TV:** CBS station serving Chico and Redding, California; Heartland Media-owned, paired with NBC affiliate KNVN, and based in Chico.
- **WXMK:** Hot Adult Contemporary station, 105.9 FM, serving Brunswick, Georgia; owned by Golden Isles Broadcasting.
- **WLMR:** Religious-format AM station serving Chattanooga, Tennessee; owned by Wilkins Communications, with USA Radio Network programming. Formerly country
and an early talk-radio station.
-
</item 11>

<item 12>
KKBN
KKBN (93.5 FM) The Cabin a radio station since 1986 broadcasting a Country music format since March 2000.

 Licensed to Twain Harte, California, United States, the station serves the greater Mother Lode area comprising Tuolumne and Calaveras Counties with a combined
population of approximately 110,000.

 The station is currently owned by Clarke Broadcasting Corporation.
</item 12>

<item 13>
KMBC-TV
KMBC-TV, virtual channel 9 (UHF digital channel 29), is the ABC-affiliated television station licensed to Kansas City, Missouri, United States and also serving
Kansas City, Kansas.

 The station is owned by the Hearst Television subsidiary of the Hearst Corporation, as part of a duopoly with CW affiliate KCWE (channel 29).

 The two stations share studio facilities located at the Winchester Business Center on Winchester Avenue and East 63rd Street (near Swope Park, off of I-435) in
southeastern Kansas City, Missouri; KMBC-TV maintains transmitter facilities located near the Blue River in eastern Kansas City.

 On cable, KMBC-TV is available on Charter Spectrum, Comcast Xfinity and Consolidated Communications channel 12, and Google Fiber and AT&T U-verse channel 9.

 There is a high definition feed provided on Spectrum digital channel 1200, Xfinity channel 812, Consolidated channel 610 and U-verse channel 1009.
</item 13>

<item 14>
KQIP-LP
KQIP-LP (107.1 FM) is a radio station licensed to Chico, California, United States, the station serves the Chico area.

 The station is currently owned by Calvary Chapel of Chico.

 KQIP 107.1 FM is a low power FM radio station in Chico, California however it also broadcasts online.

 The radio station airs Bible studies from several Calvary Chapel pastors, as well as a small selection of Christian music.

 The radio station also airs Pastor Sam Allen from Calvary Chapel Chico on The Calvary Road Radio Broadcast, a weekday radio program.

 Listen Live at: http://ccchico.com/KQIP
</item 14>

<item 15>
WXMK
WXMK (105.9 FM) is a radio station broadcasting a Hot Adult Contemporary format.

 Licensed to Dock Junction, Georgia, USA, the station serves the Brunswick area.

 Better known as Magic 105.9 "The Golden Isles Number 1 Hit Music Station."

 The station is currently owned by Golden Isles Broadcasting, LLC.
</item 15>

<item 16>
KWXL-LP
KWXL-LP (98.7 FM) is a high school radio station broadcasting a variety format.

 Licensed to Tucson, Arizona, United States, the station serves the Tucson area.

 The station is currently owned by the Tucson Unified School District.

 KWXL-LP is Tucson's only high school radio station.

 It is also a news radio station for students who attend Pueblo High Magnet School.

 Students broadcasting over the radio station are enrolled in a "Writing/Reporting for Broadcasting" class with instructor Sarah Walson.

 Originally started by Douglas Potter, who retired in 2006.

 Listeners can also find FM 98.7, KWXL on iTunes.
</item 16>

<item 17>
KXMB-TV
KXMB-TV, channel 12, is the CBS-affiliated television station for Bismarck, North Dakota.

 It broadcasts a high definition digital signal on VHF channel 12 (or virtual channel 12.1 via PSIP) from a transmitter near St. Anthony.

 The station can also be seen on Midcontinent cable channel 11 in Bismarck-Mandan, and cable channel 12 in most other areas.

 There is a high definition feed provided on Midcontinent digital channel 611.
</item 17>

<item 18>
KDCU-DT
KDCU-DT, virtual and UHF digital channel 31, is a Univision-affiliated television station serving Wichita, Kansas, United States that is licensed to Derby.

 The station is owned by the Entravision Communications Corporation; Gray Television, which owns CBS affiliate KWCH-DT (channel 12) and CW affiliate KSCW-DT
(channel 33), operates KDCU under a joint sales agreement.

 KDCU's offices and master control operations are based at KWCH and KSCW's joint studio facilities on 37th Street in northeast Wichita; KDCU maintains
transmitter facilities located in rural northwestern Sedgwick County (northeast of Colwich).

 On cable, the station is available in standard definition on Cox Communications channel 15 and AT&T U-verse channel 31, and in high definition on Cox digital
channel 2015 and U-verse channel 1031.
</item 18>

<item 19>
WVNH
WVNH (91.1 FM) is a radio station broadcasting a Christian radio format.

 Licensed to Concord, New Hampshire, United States, the station serves the Concord area.

 The station is currently owned by New Hampshire Gospel Radio, Inc.

 Programming is simulcast on WANH (91.5 FM) in Meredith, serving the Lakes Region.
</item 19>

<item 20>
KLIK
In the 1970s and early 1980s KLIK was known as the Live 95 as its broadcasts were all programmed by live deejays, talk hosts and newscasters rather than by a
satellite or automation system.

 KLIK once operated with an FM sister station in the 1970s and 1980s known was KJFF 106.9 FM a 100,000 watt semi-automated easy listening music station with a
large regional coverage signal.

 In the early 1980s KLIK and KJFF-FM together were sold by the local Jefferson City operators to a regional group broadcaster, and newspaper publisher, Brill
Media.

 In about 1982, KJFF-FM 106.9 FM became an adult contemporary music station, initially with a satellite delivered music format, and easy listening music was
phased out along with the KJFF call letters which were replaced by the new FM call signs of KTXY.

 KLIK 950 AM transitioned over from AC/Contemporary music at about the same time to a 24-hour-a-day live country/western format known as 95 Country.
</item 20>
=== END ITEM id=1e8ac7937ed6c4b0 ===
