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

This file has 5 items.

=== ITEM id=2fabfc38f31a99dd ===
Gold sentences and facts:
Sentence 0:  In 2010, he began providing vocals and guitar in the pop rock band Ashland HIGH.
  Fact 0.0: In 2010, the person referred to as "he" began providing vocals in the pop rock band Ashland HIGH.
  Fact 0.1: In 2010, the person referred to as "he" began providing guitar in the pop rock band Ashland HIGH.
Sentence 1: Jizzy Pearl (born James Wilkinson) is an American vocalist that was born on March 17, 1958, in Chicago, Illinois.
  Fact 1.0: Jizzy Pearl was born James Wilkinson.
  Fact 1.1: Jizzy Pearl is an American vocalist.
  Fact 1.2: Jizzy Pearl was born on March 17, 1958.
  Fact 1.3: Jizzy Pearl was born in Chicago, Illinois.

Retrieved items:
<item 1>
Shrinking Violet (album)
Shrinking Violet is the sixth album by glam metal band L.A. Guns, first released on June 1, 1999, through Perris Records, and is the only L.A. Guns album with
singer Jizzy Pearl.

 The album was reissued, with bonus tracks and new artwork, on May 24, 2010, through Favored Nations.

 The album was produced by former Guns N' Roses guitarist Gilby Clarke who also provided additional guitars on the track "Dreamtime".
</item 1>

<item 2>
Gold (Metro Station EP)
Gold is an EP by American pop rock band Metro Station released in 2014.

 It was the band's first release after Trace Cyrus' return to the group in 2014.
</item 2>

<item 3>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 3>

<item 4>
Brother Clyde (album)
Brother Clyde is the debut studio album from alternative rock group Brother Clyde.

 It is the first side-project from country music singer Billy Ray Cyrus.

 The album features duets with Cyrus' son Trace Cyrus as well as Dolly Parton, who Cyrus said "wanted to rock."

 It was released on August 10, 2010.

 Its first single, "Lately", which features rapper King Phaze, was issued to digital retailers on June 29, 2010, and a music video, which was directed by Cyrus,
was released for the song in July 2010.
</item 4>

<item 5>
Ron Cyrus
Ronald Ray "Ron" Cyrus (July 10, 1935 – February 28, 2006) was an American Democratic politician and public servant in Greenup County, Kentucky.

 He was the father of American country music singer/actor Billy Ray Cyrus and the paternal grandfather of Trace Cyrus, Miley Cyrus and Noah Cyrus.
</item 5>

<item 6>
Jizzy Pearl
Jizzy Pearl (born James Wilkinson) is an American vocalist that was born on March 17, 1958, in Chicago, Illinois.

 He's had notable performances in several heavy metal and hard rock groups.

 He first fronted the band Data Clan, which eventually became Love/Hate.

 Pearl has also sung for L.A. Guns, Ratt, Adler's Appetite, and other, lesser known acts.
</item 6>

<item 7>
Metro Station (band)
Metro Station is an American pop rock band that was formed in Los Angeles by Trace Cyrus and Mason Musso.

 In late 2006, the band signed a recording contract with Columbia Records and RED Ink Records.

 The band is best known for the Top 10 "Billboard" hit single "Shake It" from the group's self-titled debut album.

 In 2010, tension between Cyrus and Musso caused the band to go on hiatus.

 In 2011 the band returned, however it was announced that Cyrus was no longer a part of the group and Musso had purchased the rights to the name.

 An EP entitled "Middle of the Night" was released in 2013, which was led by the single "Every Time I Touch You".

 In 2014 Cyrus and a new drummer, Spencer Steffan came to the band and a new single entitled "Love & War" was released.

 In 2015, the band released a second full-length album titled "Savior".
</item 7>

<item 8>
Quiet Riot 10
Quiet Riot 10 (also alternatively known as just 10, or Quiet Riot Number 10) is the twelfth studio album by the heavy metal band Quiet Riot, which was released
on June 27, 2014.

 It is their first studio album since 1988's "QR" not to feature longtime and founding vocalist Kevin DuBrow in any newly recorded material, due to his death in
November 2007.

 It is also the band's first album since reuniting in 2010.

 Although a studio album, the final four tracks on "Quiet Riot 10" are live performances taken from some of the band's final shows with DuBrow in 2007.

 Love/Hate vocalist Jizzy Pearl joined the band in November 2013 and performs lead vocals on the six studio tracks.
</item 8>

<item 9>
Somebody Said a Prayer
"Somebody Said a Prayer" is a song written by Neil Thrasher and Craig Wiseman, and recorded by American country music artist Billy Ray Cyrus.

 It was released in August 2008 as the first single from the album "Back to Tennessee".

 The song first charted on the "Billboard" Hot Country Songs chart at number 53 for the chart week of August 16, 2008.

 "Somebody Said a Prayer" was also made into a music video with a cameo from Cyrus' son, Trace Cyrus.
</item 9>

<item 10>
Diamond Rio
Diamond Rio is an American country and Christian country music band.

 The band was founded in 1982 as an attraction for the Opryland USA theme park in Nashville, Tennessee, and was originally known as the Grizzly River Boys, then
the Tennessee River Boys.

 It was founded by Matt Davenport, Danny Gregg, and Ty Herndon, the last of whom became a solo artist in the mid-1990s.

 After undergoing several membership changes in its initial years, the band has consisted of the same six members since 1989: Marty Roe (lead vocals, rhythm
guitar), Gene Johnson (mandolin, guitar, fiddle, tenor vocals), Jimmy Olander (lead guitar, Dobro, banjo), Brian Prout (drums), Dan Truman (keyboards, organ,
synthesizer), and Dana Williams (bass guitar, baritone vocals).
</item 10>

<item 11>
Noah Cyrus
Noah Lindsey Cyrus (born January 8, 2000) is an American actress and singer.

 She voiced the title role in the English version of the 2009 animated feature film "Ponyo".

 In 2016, she released her debut single "Make Me (Cry)", featuring vocals from Labrinth.

 Her debut album is set to be released in late 2017.

 She is the youngest daughter of Tish Cyrus and Billy Ray Cyrus and the younger sister of Miley Cyrus and Trace Cyrus.
</item 11>

<item 12>
Zachary Throne
As a singer, Zachary has sung on many TV and radio jingles.

 He provided the singing voice for the character, "Mark Winkle" on the television series, "California Dreams" as well as the singing voice for the character,
"Greg Brady" in the films, "The Brady Bunch Movie" and "A Very Brady Sequel".

 Currently, he resides in Las Vegas, Nevada where he performs in many shows.

 From 2012-2014, he was the lead singer/lead guitar player/bass player for the Sin City Sinners, a group that also featured former Faster Pussycat guitarist and
co-founder Brent Muscat as well as Slash bass player, Todd Kerns.

 .

 With the group, he recorded two albums, "DIVEBAR Days Revisited" and "A Sinners Christmas 2", both released in 2013.
</item 12>

<item 13>
Jimmy Chamberlin
James Joseph Chamberlin (born June 10, 1964) is an American drummer and record producer.

 He is best known as the drummer for the alternative rock band The Smashing Pumpkins.

 Following the 2000 breakup of the band, Chamberlin joined Pumpkins frontman Billy Corgan in the supergroup Zwan and also formed his own group, the Jimmy
Chamberlin Complex.

 In 2005, Chamberlin joined Corgan in reforming The Smashing Pumpkins; he eventually left the group in March 2009, though he returned again in 2015 for a summer
tour.

 He performed in the group Skysaw until 2012.

 He is currently active under the Jimmy Chamberlin Complex name.

 In addition to his current work as CEO, Chamberlin has joined Chicago jazz saxophonist Frank Catalano for a string of 2013–15 performances in the Chicago area.

 An EP by Catalano and Chamberlin "Love Supreme Collective - EP" was released on the 29th of July 2014.
</item 13>

<item 14>
The Preytells
The Preytells were an Australian indie rock band from Perth, formed in 2004 by Jessica Bennett (a.k.a. Audrey Tell) on lead guitar and backing vocals, Simon
Okely (a.k.a. Will Tell) on guitar and lead vocals, Jaclyn Pearson on drums and percussion and Cameron Stewart on bass guitar and backing vocals.

 Their sole album, "Flood Songs/June Songs", was issued in September 2009; before they disbanded later that year.

 Their single, "Shout!"

 ( May 2008), was nominated for WAM Song of the Year in the Pop category in 2008; while, "Lord Hold My Hand", was nominated for the same category in 2009.
</item 14>

<item 15>
Cosmic Dust (band)
Cosmic Dust, also known as the Cosmic Dust Fusion Band, is an instrumental jazz band formed in 1990 by Jim Templeton.

 The band was the first well-known group that guitarist Myles Kennedy played in.

 The original lineup consisted of Jim Templeton on keyboard, Gary Edighoffer on saxophone, Clipper Anderson on double bass, Myles Kennedy on guitar, and Scott
Reusser on drums.

 Kennedy eventually left the band and went on to become the lead vocalist/lead guitarist for a jazz fusion group called Citizen Swing and later an alternative
rock band called The Mayfield Four.

 Kennedy is now fronting and playing guitar for the hard rock/alternative metal band Alter Bridge, which he helped form with Creed members Mark Tremonti, Scott
Phillips, and Brian Marshall in 2004, and is also the lead vocalist for Slash's solo band on tour.
</item 15>

<item 16>
Trace Cyrus
Trace Dempsey Cyrus (born Neil Timothy Helson; February 24, 1989) is an American musician.

 The son of country singer Billy Ray Cyrus and brother of recording artist Miley Cyrus, he is the backing vocalist and bassist of the band Metro Station.

 He left the band in 2010 but returned in 2014.

 In 2010, he began providing vocals and guitar in the pop rock band Ashland HIGH.

 He also owns the clothing company From Backseats to Bedrooms.
</item 16>

<item 17>
Collins &amp; Harlan
Collins & Harlan, the team of Arthur Collins and Byron G. Harlan formed a popular comic duet between 1903 and 1926.

 They sang ragtime standards as well as what were known as "Coon songs" – music sung by white performers in a black dialect.

 Their material also employed many other stereotypes of the time including Irishmen and farmers.

 Fellow recording artist Billy Murray nicknamed them "The Half-Ton Duo" as both men were rather overweight.

 Collins and Harlan produced many number one hits with recordings of minstrel songs such as "My Gal Irene", "I Know Dat I'll be Happy Til I Die", "Who Do You
Love?"

 and "Down Among the Sugarcane".

 Their song "That Funny Jas Band from Dixieland", recorded November 8, 1916, is among the first recorded uses of the word "jas" which eventually evolved to
"jass", and to the current spelling "jazz".
</item 17>

<item 18>
Lonesome Pine Fiddlers
None of them ever had a music lesson yet excelled on every instrument they touched.

 Natives of the Gilbert Creek region of southern West Virginia, Cousin Ezra, along with brothers Ireland (Lazy Ned) and Curly Ray Cline, were part of the
original Lonesome Pine Fiddlers from about 1938, a group that worked on radio at WHIS Bluefield, West Virginia.

 During World War II, Ned was killed in action.

 When the Pine Fiddlers resumed regular daily broadcasts, Charlie, who played multiple instruments, joined them on a regular basis.

 Charlie returned to the Fiddlers briefly before becoming a member of Bill Monroe's Blue Grass Boys.

 During 1952-1955, Charlie worked off and on with Monroe, recording some 38 songs, all on Decca.

 It has been said that he played every instrument at one time or another in the Monroe group except mandolin.

 Charlie spent most of 1953 back with the Lonesome Pine Fiddlers working at WJR radio in Detroit.

 When Ezra brought the band to Pikeville, Kentucky, in November, Charlie rejoined Bill Monroe.
</item 18>

<item 19>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 19>

<item 20>
Billy Corgan
William Patrick "Billy" Corgan Jr. (born March 17, 1967) is an American musician, songwriter, producer, poet, and entrepreneur.

 He is best known as the lead singer, primary songwriter, guitarist, and sole permanent member of The Smashing Pumpkins.

 Formed by Corgan and guitarist James Iha in Chicago, Illinois, in 1988, the band quickly gained steam with the addition of bassist D'arcy Wretzky and drummer
Jimmy Chamberlin.

 Strong album sales and large-scale tours propelled the band's increasing fame in the 1990s until their break-up in 2000.

 Corgan started a new band called Zwan, and after their quick demise, he released a solo album ("TheFutureEmbrace") and a collection of poetry ("Blinking with
Fists") before setting his sights on reforming Smashing Pumpkins.
</item 20>
=== END ITEM id=2fabfc38f31a99dd ===

=== ITEM id=f0ec6b2648463c00 ===
Gold sentences and facts:
Sentence 0: Age of Chance were a British alternative rock-dance crossover band from Leeds, England active from 1985 to 1991.
  Fact 0.0: Age of Chance was a British alternative rock-dance crossover band.
  Fact 0.1: Age of Chance was from Leeds, England.
  Fact 0.2: Age of Chance was active from 1985 to 1991.
Sentence 1: Vector was a rock band formed in Sacramento, California in the early 1980s by Jimmy Abegg, Steve Griffith and Charlie Peacock.
  Fact 1.0: Vector was a rock band.
  Fact 1.1: Vector was formed in Sacramento, California.
  Fact 1.2: Vector was formed in the early 1980s.
  Fact 1.3: Vector was formed by Jimmy Abegg.
  Fact 1.4: Vector was formed by Steve Griffith.
  Fact 1.5: Vector was formed by Charlie Peacock.

Retrieved items:
<item 1>
Multivariate random variable
In probability, and statistics, a multivariate random variable or random vector is a list of mathematical variables each of whose value is unknown, either
because the value has not yet occurred or because there is imperfect knowledge of its value.

 The individual variables in a random vector are grouped together because they are all part of a single mathematical system — often they represent different
properties of an individual statistical unit.

 For example, while a given person has a specific age, height and weight, the representation of these features of "an unspecified person" from within a group
would be a random vector.

 Normally each element of a random vector is a real number.
</item 1>

<item 2>
Word2vec
Word2vec is a group of related models that are used to produce word embeddings.

 These models are shallow, two-layer neural networks that are trained to reconstruct linguistic contexts of words.

 Word2vec takes as its input a large corpus of text and produces a vector space, typically of several hundred dimensions, with each unique word in the corpus
being assigned a corresponding vector in the space.

 Word vectors are positioned in the vector space such that words that share common contexts in the corpus are located in close proximity to one another in the
space.
</item 2>

<item 3>
Jerry Adams
Jerry McKee Adams, FAA, FRS (born 17 June 1940) is an Australian-American molecular biologist whose research into the genetics of haemopoietic differentiation
and malignancy, led him and his wife, Professor Suzanne Cory, to be the first two scientists to pioneer gene cloning techniques in Australia, and to
successfully clone mammalian genes.
</item 3>

<item 4>
Viceland (Canada)
Viceland is a Canadian English language Category A specialty channel.

 Owned by Rogers Media, it is a Canadian version of Vice Media's Viceland network, and broadcasts lifestyle-oriented documentary and reality series aimed
towards a young adult demographic.
</item 4>

<item 5>
Scalar multiplication
In mathematics, scalar multiplication is one of the basic operations defining a vector space in linear algebra (or more generally, a module in abstract
algebra).

 In common geometrical contexts, scalar multiplication of a real Euclidean vector by a positive real number multiplies the magnitude of the vector without
changing its direction.

 The term "scalar" itself derives from this usage: a scalar is that which scales vectors.

 Scalar multiplication is the multiplication of a vector by a scalar (where the product is a vector), and must be distinguished from inner product of two
vectors (where the product is a scalar).
</item 5>

<item 6>
Vector (band)
Vector was a rock band formed in Sacramento, California in the early 1980s by Jimmy Abegg, Steve Griffith and Charlie Peacock.

 The band had several drummers over the years, including Aaron Smith and Bruce Spencer, both of whom also played drums for The 77s.
</item 6>

<item 7>
Transstadial transmission
Transstadial transmission occurs when a pathogen remains with the vector from one life stage ("stadium") to the next.

 For example, the bacteria "Borrelia burgdorferi", the causative agent for Lyme disease, infects the tick vector as a larva, and the infection is maintained
when it molts to a nymph and later develops as an adult.

 This type of transmission is seen in other parasites like viruses or "Rickettsia".

 In addition to ticks, mites are another common vector.

 Some sources consider transstadial transmission a type of horizontal transmission, whereas other sources consider it vertical or partial vertical transmission.
</item 7>

<item 8>
V404 Cygni
V404 Cygni is a microquasar and a binary system consisting of a black hole with a mass of about and an early K companion star of mass slightly smaller than the
Sun in the constellation of Cygnus.

 The star and the black hole orbit each other every at fairly close range.

 Due to their proximity and the intense gravity of the black hole, the companion star loses mass to an accretion disk around the black hole and ultimately to
the black hole itself.
</item 8>

<item 9>
AES+F
AES+F is an artist collective of four Russian artists: Tatiana Arzamasova (1955), Lev Evzovich (1958), Evgeny Svyatsky (1957), and Vladimir Fridkes (1956).

 It was first formed as AES Group in 1987 by Arzamasova, Evzovich, and Svyatsky, becoming AES+F when Fridkes joined in 1995.

 The collective works in photography, video, installation, and animation, as well as more traditional media, such as painting, drawing, and sculpture.

 AES+F's early work included performance, installation, painting, and illustration.

 Well known for their monumental video-art installations that Gareth Harris describes as "monumental painting set in motion", AES+F create grand visual
narratives that explore contemporary global values, vices and conflicts.
</item 9>

<item 10>
Age of Chance
Age of Chance were a British alternative rock-dance crossover band from Leeds, England active from 1985 to 1991.

 They were perhaps most known for their mutant metallic cover of Prince's "Kiss" which topped the UK Indie Chart in 1986, and peaked at No. 50 in the UK Singles
Chart in January the following year.

 Despite signing for major label Virgin, and being favourites with the UK music press, they never enjoyed a major hit in the UK, although "Don't Get Mad… Get
Even" reached No. 8 on the US "Billboard" Hot Dance/Club Play chart.
</item 10>

<item 11>
Chao (Sonic)
Chao ( ; Japanese: チャオ ) are fictional life forms in the "Sonic the Hedgehog" video game series published by Sega.

 They are small, childlike creatures that go through a complex life cycle and exist in several visual forms depending on how they are raised.

 Developer Sonic Team incorporated Chao into the games to encourage players to explore levels and support the good–evil dichotomy of "Sonic Adventure 2".
</item 11>

<item 12>
Robin Chase
Robin Chase is a transportation entrepreneur.

 She is co-founder and former CEO of Zipcar.

 She is also the founder and former CEO of Buzzcar, a peer-to-peer car sharing service, acquired by Drivy.

 She also started the defunct GoLoco.org, a ride-sharing company.

 She is co-founder and Executive Chairman of Veniam, a vehicle network communications company.

 She authored the book, Peers Inc: How People and Platforms are Inventing the Collaborative Economy and Reinventing Capitalism.
</item 12>

<item 13>
New Valley LLC
New Valley LLC is an investment company owned by Vector Group.

 Western Union was renamed New Valley in the early 1990s as the corporate parent of all Western Union related businesses.

 In 1994, New Valley sold its Western Union businesses to First Financial Management (later acquired by First Data) for $1.2 Billion.

 After more than 100 years of being a publicly traded entity, New Valley became a wholly owned subsidiary of Vector Group on December 13, 2005 when Vector Group
acquired the remaining 42.3% of New Valley's common shares that it did not already own.

 New Valley presently has a 70% stake in Douglas Elliman Realty, the largest residential real estate brokerage in the New York metropolitan area.

 The company also has stakes in various hotels and golf courses in the United States.

 In conjunction with the spin-off of its Ladenburg Thalmann subsidiary New Valley retained a 7.6% stake in Ladenburg Thalmann Financial Services, an investment
bank and stock brokerage based in Miami.
</item 13>

<item 14>
A Wind in the Door
A Wind in the Door is a young adult science fantasy novel by Madeleine L'Engle.

 It is a companion book to "A Wrinkle in Time", and part of the Time Quintet.
</item 14>

<item 15>
Kinetic Records
Kinetic Records was a New York City-based record label founded by Steve Lau (founding member of Sire Records act the Ocean Blue), that launched the careers of
artists and DJs such as Paul Oakenfold, BT, Ray Munns, Deepsky, Kosheen, Tilt, Timo Maas, Grace, Sandra Collins, Billy Thermal, Binary Finary, and Shpongle.

 Other successful artists on the label included Ash, Sasha and John Digweed, South, Faithless, DJ DAN, LTJ Bukem, Dario G, Luomo, Infected Mushroom, Max Graham,
Dave Ralph Music Instructor, and Hybrid.

 It was also well known for its Tranceport series, of which Paul Oakenfold's first installment is considered to be the breakthrough record for the trance genre
with the highest sales of any mix compilation.

 The release of Sasha's Airdrawndagger and Sasha and Digweed's mix compilation "Communicate" were also big releases for the label.

 Kinetic was the exclusive distributor of the Perfecto label in the US as well as the Another Late Night compilation series, which featured Howie B., Fila
Brazillia, and Rae and Christian.
</item 15>

<item 16>
Karen Joy Fowler
Karen Joy Fowler (born February 7, 1950) is an American author of science fiction, fantasy, and literary fiction.

 Her work often centers on the nineteenth century, the lives of women, and alienation.
</item 16>

<item 17>
Cicaré CK.1
The Cicaré CK.1 (originally, the CH.III Colibrí) was a light helicopter developed in Argentina in the 1970s.

 It was a small, single-rotor aircraft of pod-and-boom configuration with a fully enclosed bubble canopy that could seat three people side-by-side.

 Cicaré's previous helicopter designs had attracted the attention of the Argentine Air Force, which in 1974 contracted him to develop a light helicopter for
training and also marketed for agricultural use.

 A prototype, registered "LV-X62" flew in September 1976, and the Air Force placed an order for five pre-production machines.

 However, development was terminated at this point.
</item 17>

<item 18>
Three Ages
Three Ages is a 1923 black-and-white American feature-length silent comedy film starring comedian Buster Keaton and Wallace Beery.

 The first feature Keaton wrote, directed, produced, and starred in (unlike "The Saphead" (1920), in which he only acted), Keaton structured the film like three
inter-cut short films.

 The structure also worked as a satire of D. W. Griffith's 1916 film "Intolerance".

 The film was shot in this manner as a kind of insurance for the studio.

 While Keaton was a proven success in the short film medium, he had yet to prove himself as a feature-length star.

 Had the project flopped, the film would have been broken into three short films, each covering one of the 'Ages.'
</item 18>

<item 19>
Christopher Evans (author)
Christopher Evans (born 1951 in Tredegar, Wales) is a British science fiction writer and children's author.

 His novels include "Capella's Golden Eyes" (1980), "The Insider" (1981), "Mortal Remains" (1995) and "Ice Tower" (2000).

 He is the co-editor (with Robert Holdstock) of three original SF anthologies, "Other Edens" (1987), "Other Edens II" (1988) and "Other Edens III" (1989).
</item 19>

<item 20>
Vektroid
Ramona Andra Xavier (born August 19, 1992, known by her primary alias Vektroid) is an American electronic musician from Portland, Oregon.

 She has released music under her primary Vektroid alias, as well as others, such as dstnt, Laserdisc Visions, New Dreams Ltd., Macintosh Plus, Virtual
Information Desk, and PrismCorp Virtual Enterprises.

 Xavier played a prominent role in the popularization of the vaporwave subgenre with the release of her only studio album under her Macintosh Plus alias,
"Floral Shoppe", in 2011.

 The album helped popularize the vaporwave genre throughout the Internet.

 Since then, she has continued to release music through Bandcamp and other online platforms, and has recently collaborated with rapper Siddiq on two albums,
"Midnight Run" and "Palacio Del Rio" (both from 2016).
</item 20>
=== END ITEM id=f0ec6b2648463c00 ===

=== ITEM id=d482e1d2a0d3aa3e ===
Gold sentences and facts:
Sentence 0: The Day the Music Died The memorial marking the crash site , 2003 Accident summary Date February 3 , 1959 ( 1959 - 02 - 03 ) Summary Spatial disorientation , loss of control in near - IMC conditions Site Near Clear Lake , Iowa , United States 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿ / ﻿ 43.220361 ° N 93.381417 ° W ﻿ / 43.220361 ; - 93.381417 Coordinates : 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿ / ﻿ 43.220361 ° N 93.381417 ° W ﻿ / 43.220361 ; - 93.381417 Passengers Crew Fatalities 4 ( all ) Survivors 0 Aircraft type Beechcraft Bonanza Operator Dwyer Flying Service , Mason City , Iowa Registration N3794N Flight origin Mason City Municipal Airport , Iowa Destination Hector Airport , North Dakota
  Fact 0.0: The Day the Music Died has a memorial marking the crash site, photographed in 2003.
  Fact 0.1: The accident date was February 3, 1959 (1959-02-03).
  Fact 0.2: The accident summary is spatial disorientation and loss of control in near-IMC conditions.
  Fact 0.3: The accident site is near Clear Lake, Iowa, United States.
  Fact 0.4: The accident site coordinates are 43°13′13.3″N 93°22′53.1″W.
  Fact 0.5: The accident site coordinates are 43.220361°N 93.381417°W.
  Fact 0.6: The accident had 4 fatalities, all of the people involved.
  Fact 0.7: The accident had 0 survivors.
  Fact 0.8: The aircraft type was a Beechcraft Bonanza.
  Fact 0.9: The operator was Dwyer Flying Service, of Mason City, Iowa.
  Fact 0.10: The aircraft registration was N3794N.
  Fact 0.11: The flight origin was Mason City Municipal Airport, Iowa.
  Fact 0.12: The flight destination was Hector Airport, North Dakota.
Sentence 1: At the time , Holly and his band , consisting of Waylon Jennings , Tommy Allsup , and Carl Bunch , were playing on the `` Winter Dance Party '' tour across the United States Midwest . Rising artists Valens and Richardson had joined the tour , as well . The long journeys between venues on board the cold , uncomfortable tour buses adversely affected the performers , with cases of flu and even frostbite . After stopping at Clear Lake to perform , and frustrated by such conditions , Holly chose to charter a plane to reach their next venue in Moorhead , Minnesota . Richardson , who had the flu , swapped places with Jennings , taking his seat on the plane , while Allsup lost his seat to Valens on a coin toss . Soon after takeoff , late at night and in poor , wintry weather conditions , the pilot lost control of the light aircraft , a Beechcraft Bonanza , which subsequently crashed into a cornfield . Everyone on board was killed . The event has since been mentioned in various songs and films . A number of monuments have been erected at the crash site and in Clear Lake , where an annual memorial concert is also held at the Surf Ballroom , the venue that hosted the artists ' last performance .
  Fact 1.0: At the time, Holly and his band were playing on the 'Winter Dance Party' tour across the United States Midwest.
  Fact 1.1: Holly's band consisted of Waylon Jennings, Tommy Allsup, and Carl Bunch.
  Fact 1.2: Rising artists Valens and Richardson had joined the tour.
  Fact 1.3: The long journeys between venues on board the cold, uncomfortable tour buses adversely affected the performers.
  Fact 1.4: The performers had cases of flu.
  Fact 1.5: The performers had cases of frostbite.
  Fact 1.6: After stopping at Clear Lake to perform, and frustrated by such conditions, Holly chose to charter a plane.
  Fact 1.7: Holly chartered the plane to reach the next venue in Moorhead, Minnesota.
  Fact 1.8: Richardson, who had the flu, swapped places with Jennings, taking Jennings's seat on the plane.
  Fact 1.9: Allsup lost his seat to Valens on a coin toss.
  Fact 1.10: Soon after takeoff, late at night and in poor, wintry weather conditions, the pilot lost control of the light aircraft.
  Fact 1.11: The light aircraft was a Beechcraft Bonanza.
  Fact 1.12: The aircraft subsequently crashed into a cornfield.
  Fact 1.13: Everyone on board was killed.
  Fact 1.14: The event has since been mentioned in various songs and films.
  Fact 1.15: A number of monuments have been erected at the crash site.
  Fact 1.16: A number of monuments have been erected in Clear Lake.
  Fact 1.17: An annual memorial concert is also held at the Surf Ballroom.
  Fact 1.18: The Surf Ballroom was the venue that hosted the artists' last performance.

Retrieved items:
<item 1>
The Day the Music Died
.. His Greatest Hits Volume 2 History of Ritchie Valens The Best of Ritchie Valens Songs `` Donna '' `` Bony Moronie '' `` La Bamba '' `` Bluebirds over the
Mountain '' `` We Belong Together '' Related Del - Fi Records Chicano rock Bob Keane The Day the Music Died ( 1959 plane crash ) La Bamba ( film ) ← 1958
Aviation accidents and incidents in 1959 ( 1959 ) 1960 → Jan 8 Southeast Airlines Flight 308 Jan 11 Lufthansa Flight 502 Feb 3 American Airlines Flight 320 Feb
3 Clear Lake crash ( `` The Day the Music Died '' ) Feb 17 Turkish Airlines Gatwick crash Apr 23 Air Charter Turkey crash May 12 Capital Airlines Flight 75 Jun
26 TWA Flight 891 Jun 30 Okinawa F - 100 crash Aug 15 American Airlines Flight 514 Aug 19 Transair Douglas Dakota accident Sep 24 TAI Flight 307 Sep 29 Braniff
Flight 542 Oct 30 Piedmont Airlines Flight 349 Nov 16 National Airlines Flight 967 Nov 21 Ariana Afghan Airlines Flight 202 Retrieved from `` https://en.
</item 1>

<item 2>
The Day the Music Died
The right wing tip had struck the ground first , sending the aircraft cartwheeling across the frozen field for 540 feet ( 160 m ) , before coming to rest
against a wire fence at the edge of Juhl 's property . The bodies of Holly and Valens had been ejected from the torn fuselage and lay near the wreckage .
Richardson 's body had been thrown over the fence and into the cornfield of Juhl 's neighbor Oscar Moffett , while pilot Peterson 's body was entangled in the
plane 's wreckage . With the rest of the entourage en route to Minnesota , ballroom manager Carroll Anderson , who had driven the party to the airport and
witnessed the plane 's takeoff , had to identify the bodies of the musicians . County coroner Ralph Smiley certified that all four victims died instantly ,
citing the cause of death as `` gross trauma to brain '' for the three artists and `` brain damage '' for the pilot . Aftermath ( edit ) Holly 's pregnant wife
, María Elena , learned of his death from the reports on television .
</item 2>

<item 3>
The Day the Music Died
In fact , no record exists of any name ever having been given to N3794N . The most widely accepted version of events was that Richardson had contracted flu
during the tour and asked Waylon Jennings for his seat on the plane . When Holly learned that Jennings was not going to fly , he said in jest : `` Well , I hope
your ol ' bus freezes up . '' Jennings responded : `` Well , I hope your ol ' plane crashes '' , a humorous but ill - fated response that haunted him for the
rest of his life . Ritchie Valens , who once had a fear of flying , asked Tommy Allsup for his seat on the plane . The two agreed to toss a coin to decide . Bob
Hale , a DJ with KRIB - AM , was working the concert that night and flipped the coin in the ballroom 's side - stage room shortly before the musicians departed
for the airport . Valens won the coin toss for the seat on the flight . In contradiction to the testimony of Allsup and Jennings , Dion has since said that
Holly approached him along with Valens and The Bopper to join the flight , not Holly 's bandmates .
</item 3>

<item 4>
The Day the Music Died
The tail light was then observed gradually descending until it disappeared out of view . Around 1 : 00 am , when Peterson failed to make the expected radio
contact , repeated attempts to establish communication were made , at Dwyer 's request , by the radio operator , but they were all unsuccessful . Later that
morning , Dwyer , having heard no word from Peterson since his departure , took off in another airplane to retrace his planned route . Within minutes , at
around 9 : 35 am , he spotted the wreckage less than 6 mi ( 9.7 km ) northwest of the airport . The sheriff 's office , alerted by Dwyer , dispatched Deputy
Bill McGill , who drove to the crash site , a cornfield belonging to Albert Juhl . The Bonanza had impacted terrain at high speed , estimated to have been
around 170 mph ( 270 km / h ) , banked steeply to the right and in a nose - down attitude .
</item 4>

<item 5>
The Day the Music Died
The rest of the party would have picked him up in Moorhead , saving him the journey in the bus and leaving him time to get some rest . Flight arrangements (
edit ) A V - tailed Bonanza similar to N3794N , the accident aircraft Surf Ballroom manager Anderson called Hubert Jerry Dwyer ( 1930 - 2016 ) , owner of the
Dwyer Flying Service , a company in Mason City , Iowa , to charter the plane to fly to Hector Airport in Fargo , the closest one to Moorhead . Flight
arrangements were made with Roger Peterson , a 21 - year - old local pilot described as a `` young married man who built his life around flying '' . The flying
service charged a fee of $36 per passenger for the flight on the 1947 single - engined , V - tailed Beechcraft 35 Bonanza ( registration N3794N ) , which could
seat three passengers plus the pilot . A popular misconception , originating from Don McLean 's eponymous song about the crash , was that the plane was called
American Pie . In fact , no record exists of any name ever having been given to N3794N .
</item 5>

<item 6>
The Day the Music Died
The musician 's son , Jay Perry , took the opportunity to have his father 's body re-examined to verify the original findings , and asked forensic
anthropologist William Bass to carry out the procedure . Among the rumors surrounding the accident that this second examination sought to verify was that an
accidental firearm discharge took place on board the aircraft and caused the crash , since two months after the event , a farmer had found at the crash site a .
22 ( 5.6 mm ) pistol known to have belonged to Buddy Holly . Another rumor had Richardson surviving the initial impact and crawling out of the aircraft in
search for help , prompted by the fact that his body was found farther from the wreckage than the other three . Bass and his team took several X-rays of
Richardson 's body and eventually concluded that the musician had indeed died instantly from extensive , nonsurvivable fractures to almost all of his bones ; no
traces of lead were found from any bullet . Coroner Smiley 's original report was , therefore , confirmed . In March 2015 , the National Transportation Safety
Board ( NTSB ) received a request to reopen the investigation into the accident . The request was made by L.J.
</item 6>

<item 7>
The Day the Music Died
Richardson , who had the flu , swapped places with Jennings , taking his seat on the plane , while Allsup lost his seat to Valens on a coin toss . Soon after
takeoff , late at night and in poor , wintry weather conditions , the pilot lost control of the light aircraft , a Beechcraft Bonanza , which subsequently
crashed into a cornfield . Everyone on board was killed . The event has since been mentioned in various songs and films . A number of monuments have been
erected at the crash site and in Clear Lake , where an annual memorial concert is also held at the Surf Ballroom , the venue that hosted the artists ' last
performance . Contents ( hide ) 1 Background 2 Flight arrangements 3 Take - off and crash 4 Aftermath 5 Official investigation 6 Subsequent investigations 7
Legacy 7.1 Notification of victims ' families 7.2 Memorials 7.2. 1 Films 7.2. 2 Memorial concerts 7.2. 3 Monuments 7.2. 4 Roads 7.2.
</item 7>

<item 8>
The Day the Music Died
Don McLean later addressed the accident in his song `` American Pie '' ( 1971 ) , dubbing it `` the Day the Music Died '' , which for McLean symbolized the ``
loss of innocence '' of the early rock - and - roll generation . See also ( edit ) Aviation portal Iowa portal Rock and Roll portal Patsy Cline plane crash
Stevie Ray Vaughan helicopter crash Bill Graham helicopter crash Randy Rhoads plane crash 1969 Newton Cessna 172 crash Lynyrd Skynyrd plane crash References (
edit ) ^ Jump up to : Suddath , Claire ( February 3 , 2009 ) . `` The Day the Music Died '' . Time . Retrieved April 29 , 2015 . Jump up ^ Everitt 2004 , p. 10
. ^ Jump up to : http://www.startribune.com/buddy-holly-the-tour-from-hell/38282249/ ^ Jump up to : Everitt 2004 , p. 13 . Jump up ^ `` Connection to Buddy
Holly Death '' . WeGoNews.com . Retrieved February 3 , 2011 .
</item 8>

<item 9>
The Day the Music Died
Mason City , Iowa Registration N3794N Flight origin Mason City Municipal Airport , Iowa Destination Hector Airport , North Dakota On February 3 , 1959 , rock
and roll musicians Buddy Holly , Ritchie Valens , and J.P. `` The Big Bopper '' Richardson were killed in a plane crash near Clear Lake , Iowa , together with
pilot Roger Peterson . The event later became known as `` The Day the Music Died '' , after singer - songwriter Don McLean referred to it as such in his 1971
song `` American Pie '' . At the time , Holly and his band , consisting of Waylon Jennings , Tommy Allsup , and Carl Bunch , were playing on the `` Winter Dance
Party '' tour across the United States Midwest . Rising artists Valens and Richardson had joined the tour , as well . The long journeys between venues on board
the cold , uncomfortable tour buses adversely affected the performers , with cases of flu and even frostbite . After stopping at Clear Lake to perform , and
frustrated by such conditions , Holly chose to charter a plane to reach their next venue in Moorhead , Minnesota .
</item 9>

<item 10>
The Day the Music Died
The Day the Music Died - wikipedia The Day the Music Died Jump to : navigation , search This article is about the plane crash . For other uses , see The Day the
Music Died ( disambiguation ) . The Day the Music Died The memorial marking the crash site , 2003 Accident summary Date February 3 , 1959 ( 1959 - 02 - 03 )
Summary Spatial disorientation , loss of control in near - IMC conditions Site Near Clear Lake , Iowa , United States 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿
/ ﻿ 43.220361 ° N 93.381417 ° W ﻿ / 43.220361 ; - 93.381417 Coordinates : 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿ / ﻿ 43.220361 ° N 93.381417 ° W ﻿ /
43.220361 ; - 93.381417 Passengers Crew Fatalities 4 ( all ) Survivors 0 Aircraft type Beechcraft Bonanza Operator Dwyer Flying Service ,
</item 10>
=== END ITEM id=d482e1d2a0d3aa3e ===

=== ITEM id=78ebfc3a3831b6fe ===
Gold sentences and facts:
Sentence 0: Nintendo claims that the design of the Pro Controller is an `` enhanced version '' of the Classic Controller and `` offers a richer experience '' . Certain games with flexible control schemes , such as Call of Duty : Black Ops II and Trine 2 : Director 's Cut , are also compatible with the Classic Controller . The Wii U Pro Controller is not compatible with previous - generation Wii games .
  Fact 0.0: Nintendo claims that the design of the Wii U Pro Controller is an enhanced version of the Classic Controller.
  Fact 0.1: Nintendo claims that the Wii U Pro Controller offers a richer experience.
  Fact 0.2: Certain games with flexible control schemes are compatible with the Classic Controller.
  Fact 0.3: Call of Duty: Black Ops II is a game with a flexible control scheme that is compatible with the Classic Controller.
  Fact 0.4: Trine 2: Director's Cut is a game with a flexible control scheme that is compatible with the Classic Controller.
  Fact 0.5: The Wii U Pro Controller is not compatible with previous-generation Wii games.
Sentence 1: The Wii U Pro Controller ( Wii U PRO コントローラー ) is a video game controller produced by Nintendo for the Wii U video game console .
  Fact 1.0: The Wii U Pro Controller is a video game controller.
  Fact 1.1: The Wii U Pro Controller is produced by Nintendo.
  Fact 1.2: The Wii U Pro Controller is made for the Wii U video game console.
Sentence 2: The controller functions as a secondary controller released for the console , available separately . The Wii U system can be connected to up to four Wii U Pro Controllers at one time , however Super Smash Bros. for Wii U allows the usage of more than 4 . Like more traditional controllers , it features standard analog sticks and face buttons . Like the Wii U GamePad and Classic Controller Pro and unlike other eighth generation controllers ( i.e. , the DualShock 4 and the Xbox One Controller ) , the triggers are digital ( i.e. , not analog ) .
  Fact 2.0: The Wii U Pro Controller functions as a secondary controller for the Wii U.
  Fact 2.1: The Wii U Pro Controller was released for the console.
  Fact 2.2: The Wii U Pro Controller is available separately.
  Fact 2.3: The Wii U console can be connected to up to four Wii U Pro Controllers at one time.
  Fact 2.4: Super Smash Bros. for Wii U allows the use of more than four controllers.
  Fact 2.5: The Wii U Pro Controller has standard analog sticks.
  Fact 2.6: The Wii U Pro Controller has face buttons, like more traditional controllers.
  Fact 2.7: The Wii U Pro Controller has digital triggers, not analog triggers.
  Fact 2.8: The Wii U GamePad has digital triggers.
  Fact 2.9: The Classic Controller Pro has digital triggers.
  Fact 2.10: Unlike the DualShock 4 and the Xbox One Controller, the Wii U Pro Controller has digital triggers.

Retrieved items:
<item 1>
Wii U Pro Controller
wikipedia.org/w/index.php?title=Wii_U_Pro_Controller&oldid=837880962 '' Categories : Nintendo controllers Wii U Hidden categories : Pages using deprecated image
syntax Articles containing Japanese - language text Talk About Wikipedia Deutsch Español Italiano Português Edit links This page was last edited on 23 April
2018 , at 16 : 07 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree
to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 1>

<item 2>
Wii U Pro Controller
nintendolife.com . October 3 , 2013 . Retrieved August 16 , 2014 . Jump up ^ `` Wii U Pro Controller Boasts 80 - Hour Battery Life - IGN '' . Uk.ign.com .
October 16 , 2012 . Retrieved September 21 , 2013 . Jump up ^ Liebl , Matt ( June 12 , 2012 ) . `` Nintendo defends Wii U Pro Controller design '' . GameZone .
Retrieved July 28 , 2012 . Jump up ^ `` Wii U Pro Controller Not Compatible With Wii Games '' . Tomshardware.com . Retrieved November 26 , 2012 .
</item 2>

<item 3>
Wii U Pro Controller
The Wii U Pro Controller is not compatible with previous - generation Wii games . References ( edit ) Jump up ^ Franich , Darren ( June 3 , 2012 ) . `` The Wii
U Pro Controller looks very familiar ... '' EW.com . Retrieved July 28 , 2012 . Jump up ^ Kain , Erik ( June 5 , 2012 ) . `` Nintendo 's Smart Decision With Its
Wii U Pro Controller '' . Forbes . Retrieved July 28 , 2012 . Jump up ^ Grubb , Jeffrey ( June 3 , 2012 ) . `` Nintendo 's Wii U Pro Controller may make
Microsoft blush '' . VentureBeat . Retrieved July 28 , 2012 . Jump up ^ How to Sync a Wii Remote with a Wii U Console Jump up ^ `` Wii U Pro Controller and 3DS
share the same battery '' . gonintendo.com . November 9 , 2012 . Retrieved August 16 , 2014 . Jump up ^ `` We Opened Up The Nintendo 2DS And Found A 1300mAh
Battery Inside '' .
</item 3>

<item 4>
Wii U Pro Controller
Wii U Pro Controller - wikipedia Wii U Pro Controller Jump to : navigation , search Wii U Pro Controller Wii U Pro Controller Manufacturer Nintendo Type Video
game controller Generation Eighth generation Retail availability November 18 , 2012 Input 2 × analog sticks Digital d - pad 10 × digital face buttons ( two
buttons found under analog sticks ; controller features additional button for syncing purposes ) 2 × digital shoulder buttons 2 × digital triggers Connectivity
Bluetooth Power 1300 mAh , Mini USB B connector ( recharge ) Predecessor Wii Remote ( Plus ) and Classic Controller ( Pro ) Successor Nintendo Switch Pro
Controller The Wii U Pro Controller ( Wii U PRO コントローラー ) is a video game controller produced by Nintendo for the Wii U video game console . History ( edit )
Nintendo unveiled the Wii U Pro Controller at E3 2012 ; the controller is aimed towards attracting `` hardcore '' players to the platform with a more
traditional design , to make the Wii U more competitive with Sony 's and Microsoft 's offerings . Many video game journalists have noted the similarity between
the controller and Microsoft 's Xbox 360 Controller .
</item 4>

<item 5>
History of Nintendo
Law360.com . Retrieved 17 December 2014 . Jump up ^ `` Wii European launch details announced '' . GamesIndustry.biz. 15 September 2006 . Retrieved 18 December
2014 . Jump up ^ Internet Archive Wayback Machine Jump up ^ Gaudiosi , John ( 25 April 2007 ) . `` The untold story of how the Wii beat the Xbox , PlayStation
'' . CNN.com . Retrieved 18 December 2014 . Jump up ^ Stan Schroeder , Mashable ( 25 April 2011 ) . `` Nintendo confirms Wii successor for 2012 '' . CNN.com .
Retrieved 2012 - 10 - 31 . Jump up ^ `` Wii U confirmed for Europe this year '' . Metro . Jump up ^ `` WiiU Price and Release Date Announced '' . WiiU News .
2012 - 09 - 13 . Retrieved 2012 - 09 - 13 . Jump up ^ `` Nintendo Network @ E3 2011 - Introducing Wii U '' . Web.archive.org. 2011 - 06 - 15 .
</item 5>

<item 6>
History of Nintendo
Nintendo 3DS , Wii U , and Nintendo Switch ( edit ) Main articles : Nintendo 3DS , Nintendo 3DS XL , Nintendo 2DS , New Nintendo 3DS , Wii U , and Nintendo
Switch The Wii U console with Wii U GamePad On February 26 , 2011 , the Nintendo 3DS was released in Japan . It was released on March 25 and 27 to Europe and
the US , respectively . The 3DS was part of a large wave of 3D technologies being released at the time ; unlike most of these , the 3DS did not use 3D glasses
for its 3D effect , and instead used parallax barrier autostereoscopy . On April 25 , 2011 , Nintendo confirmed that they were making a new console to be
released in 2012 . On June 7 , 2011 , the console was announced as being named the Wii U . The Wii U is Nintendo 's first console to be able to play video games
in 1080p HD .
</item 6>

<item 7>
Wii U Pro Controller
Tomshardware.com . Retrieved November 26 , 2012 . Wii U Hardware Wii U GamePad Off - TV Play Wii U Pro Controller Wii accessories Wii Remote ( Plus ) MotionPlus
Nunchuk Classic Controller Balance Board Wii Speak Third - party accessories Amiibo Online service Nintendo Network Miiverse Nintendo eShop Nintendo TVii Amazon
Instant Video / LoveFilm Hulu Plus Netflix TiVo SpotPass System software Home Menu Amazon Instant Video LoveFilm Crunchyroll Hulu Napster Netflix Niconico Mii
Maker YouTube Wii Mode Wii U Chat Games List Best - selling Balance Board Pro Controller Miis Nintendo Network Wii MotionPlus Virtual Console Japan North
America PAL region Backward compatibility Wii games Wi - Fi Connection Wii applications WiiWare games North America PAL region Wii Mode Virtual Console Japan
North America PAL region Wii series Street U Fit U Party U Sports Club Miscellaneous List of Wii games on Wii U eShop Licensed toolkits Integrated Nintendo Web
Framework Unity Supported Autodesk Gameware CryEngine ( 4th generation ) Havok Gamebryo Umbra Unreal Engine 3 ← Predecessor : Wii Follow - up : Nintendo Switch
→ Retrieved from `` https://en.wikipedia.org/w/index.
</item 7>

<item 8>
History of Nintendo
During the Electronics Entertainment Expo in 2011 , Nintendo 's press conference put a great amount of stress on the abilities and innovations of the new
controller , a unit resembling a tablet . Many gamers were confused after the press conference about whether the Wii U is an entirely new system or just a new
controller for the Wii . The Wii U was , however , a whole new home console system developed by Nintendo . The system was released on November 18 , 2012 in
North America , November 30 , 2012 in Europe and Australia , and on December 8 , 2012 in Japan . It featured a new controller with a 6.2 inch touchscreen , two
thumb pads , four shoulder buttons , a directional pad , and four lettered buttons . It also featured an accelerometer , gyroscope , camera , Near - field
communications ( NFC ) , and built - in microphone , similar those in the Nintendo 3DS . The Nintendo Switch Console in the Dock with Red and Blue Joy - Con
controllers . On July 11 , 2015 , Satoru Iwata died from a bile duct tumor at the age of 55 .
</item 8>

<item 9>
Wii U Pro Controller
Features ( edit ) See also : List of Wii U games that use the Wii U Pro Controller The controller functions as a secondary controller released for the console ,
available separately . The Wii U system can be connected to up to four Wii U Pro Controllers at one time , however Super Smash Bros. for Wii U allows the usage
of more than 4 . Like more traditional controllers , it features standard analog sticks and face buttons . Like the Wii U GamePad and Classic Controller Pro and
unlike other eighth generation controllers ( i.e. , the DualShock 4 and the Xbox One Controller ) , the triggers are digital ( i.e. , not analog ) . The Wii U
Pro Controller uses the same 1300mAh CTR - 003 battery found in the Nintendo 3DS and 2DS , which can last up to 80 hours before needing to be recharged .
Nintendo claims that the design of the Pro Controller is an `` enhanced version '' of the Classic Controller and `` offers a richer experience '' . Certain
games with flexible control schemes , such as Call of Duty : Black Ops II and Trine 2 : Director 's Cut , are also compatible with the Classic Controller .
</item 9>

<item 10>
History of Nintendo
It was launched in Japan on March 2 , 2006 , and three months later in North America and Europe on June 11 and June 23 , 2006 , respectively . On May 25 , 2006
, Reggie Fils - Aimé was promoted to President and COO of Nintendo of America , Inc . The former President , Tatsumi Kimishima , was promoted to Chairman of the
Board and CEO . On July 7 , 2006 , Nintendo officially established a South Korean subsidiary , Nintendo Korea , in the country 's capital , Seoul , which
replaced Daewon Media as the official distributor of Nintendo products in South Korea . Original Wii console with Wii Remote In early August 2006 , it was
revealed that Nintendo , along with Microsoft , was made the target of a patent - infringement lawsuit . Leveled by the Anascape Ltd. , the suit claimed that
Nintendo 's use of analog technology in their game controllers constitutes a violation of their patents . The lawsuit sought to recover damages from both
corporations and possibly force them to stop selling controllers with the violating technology .
</item 10>
=== END ITEM id=78ebfc3a3831b6fe ===

=== ITEM id=4e7b5f57f058c71e ===
Gold sentences and facts:
Sentence 0: NCAA Men 's National Collegiate Volleyball Championship Sport College indoor volleyball Founded 1970 No. of teams 6 ( as of 2014 ) Country United States Most recent champion ( s ) Ohio State 2 ( 3 ) TV partner ( s ) ESPNU Official website NCAA.com
  Fact 0.0: The NCAA Men's National Collegiate Volleyball Championship is a college indoor volleyball event.
  Fact 0.1: The NCAA Men's National Collegiate Volleyball Championship was founded in 1970.
  Fact 0.2: The NCAA Men's National Collegiate Volleyball Championship had 6 teams as of 2014.
  Fact 0.3: The NCAA Men's National Collegiate Volleyball Championship is held in the United States.
  Fact 0.4: Ohio State is listed as the most recent champion, with a count of 2 (3).
  Fact 0.5: The TV partner of the NCAA Men's National Collegiate Volleyball Championship is ESPNU.
  Fact 0.6: The official website of the NCAA Men's National Collegiate Volleyball Championship is NCAA.com.
Sentence 1: NCAA Men 's National Collegiate Volleyball Championship Year Site ( Host ) Host Arena Final Third Place Final / Other participants Winner Score Runner - up Third Place Score Fourth Place 1970 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 24 -- 1 ) 3 -- 0 Long Beach State UC Santa Barbara 2 -- 0 Ball State 1971 Details UCLA ( 29 -- 1 ) 3 -- 2 UC Santa Barbara Ball State 2 -- 0 Springfield 1972 Details Muncie , Indiana ( Ball State ) Irving Gymnasium UCLA ( 27 -- 7 ) 3 -- 2 San Diego State Ball State 2 -- 0 UC Santa Barbara 1973 Details San Diego ( San Diego State ) Peterson Gym San Diego State ( 21 -- 5 ) 3 -- 1 Long Beach State Ball State 2 -- 0 Army Details Santa Barbara , California ( UCSB ) Robertson Gymnasium UCLA ( 30 -- 5 ) 3 -- 2 UC Santa Barbara Ball State 2 -- 1 Springfield Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 27 -- 8 ) 3 -- 1 UC Santa Barbara Ohio State 2 -- 0 Yale 1976 Details Muncie , Indiana ( Ball State ) Irving Gymnasium UCLA ( 15 -- 2 ) 3 -- 0 Pepperdine Ohio State 2 -- 0 Springfield 1977 Details Los Angeles ( UCLA ) Pauley Pavilion USC ( 18 -- 1 ) 3 -- 1 Ohio State Pepperdine 2 -- 0 Rutgers -- Newark 1978 Details Columbus , Ohio ( Ohio State ) St. John Arena Pepperdine ( 21 -- 4 ) 3 -- 2 UCLA Ohio State 2 -- 0 Rutgers -- Newark 1979 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 30 -- 0 ) 3 -- 1 USC Rutgers -- Newark 3 -- 2 Ball State 1980 Details Muncie , Indiana ( Ball State ) Irving Gymnasium USC ( 22 -- 6 ) 3 -- 1 UCLA Ohio State 3 -- 0 Rutgers -- Newark 1981 Details Santa Barbara , California ( UCSB ) UCSB Events Center UCLA ( 32 -- 3 ) 3 -- 2 USC Penn State 3 -- 1 Ohio State 1982 Details University Park , Pennsylvania ( Penn State ) Rec Hall UCLA ( 29 -- 0 ) 3 -- 0 Penn State USC 2 -- 1 Ohio State Details Columbus , Ohio ( Ohio State ) St. John Arena UCLA ( 27 -- 4 ) 3 -- 0 Pepperdine Ohio State 3 -- 1 Penn State 1984 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 38 -- 0 ) 3 -- 1 Pepperdine George Mason 3 -- 0 Ball State 1985 Details Pepperdine ( 25 -- 2 ) 3 -- 2 USC George Mason 3 -- 0 Ball State 1986 Details University Park , Pennsylvania ( Penn State ) Rec Hall Pepperdine ( 22 -- 7 ) 3 -- 2 USC Penn State 3 -- 0 Ohio State Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 28 -- 3 ) 3 -- 0 USC Penn State 3 -- 0 Ohio State 1988 Details Fort Wayne , Indiana ( IPFW ) ACWMC USC ( 34 -- 4 ) 3 -- 2 UC Santa Barbara Ball State 3 -- 1 George Mason 1989 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 29 -- 5 ) 3 -- 1 Stanford Penn State 3 -- 0 Ball State 1990 Details Fairfax , Virginia ( George Mason ) Patriot Center USC ( 26 -- 7 ) 3 -- 1 Long Beach State Ball State 3 -- 1 Rutgers -- Newark 1991 Details Honolulu , HI ( Hawaii ) Neal S. Blaisdell Center Long Beach State ( 31 -- 4 ) 3 -- 1 USC IPFW 3 -- 1 Penn State 1992 Details Muncie , Indiana ( Ball State ) John E. Worthen Arena Pepperdine ( 24 -- 4 ) 3 -- 0 Stanford Penn State 3 -- 0 IPFW 1993 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 24 -- 3 ) 3 -- 0 Cal State Northridge Penn State 3 -- 2 Ohio State 1994 Details Fort Wayne , Indiana ( IPFW ) ACWMC Penn State ( 26 -- 3 ) 3 -- 2 UCLA Ball State 3 -- 0 IPFW 1995 Details Springfield , Massachusetts ( Springfield ) Springfield Civic Center UCLA ( 31 -- 1 ) 3 -- 0 Penn State Ball State 3 -- 1 Hawaii Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 26 -- 5 ) 3 -- 2 Hawaii Lewis and Penn State 1997 Details Columbus , Ohio ( Ohio State ) St. John Arena Stanford ( 27 -- 4 ) 3 -- 2 UCLA Ball State and Penn State 1998 Details Honolulu , HI ( Hawaii ) Stan Sheriff Center UCLA ( 28 -- 4 ) 3 -- 0 Pepperdine Lewis and Princeton 1999 Details Los Angeles ( UCLA ) Pauley Pavilion BYU ( 30 -- 1 ) 3 -- 0 Long Beach State IPFW and Penn State 2000 Details Fort Wayne , Indiana ( IPFW ) ACWMC UCLA ( 29 -- 5 ) 3 -- 0 Ohio State Penn State and Pepperdine 2001 Details Long Beach , California ( Long Beach State ) The Pyramid BYU ( 23 -- 4 ) 3 -- 0 UCLA Ohio State and Penn State 2002 Details University Park , Pennsylvania ( Penn State ) Rec Hall Hawaii ( 24 -- 8 ) † 3 -- 1 Pepperdine Ball State and Penn State 2003 Details Long Beach , California ( Long Beach State ) The Pyramid Lewis ( 29 -- 6 ) † 3 -- 2 BYU Penn State and Pepperdine Details Honolulu , HI ( Hawaii ) Stan Sheriff Center BYU ( 29 -- 4 ) 3 -- 2 Long Beach State Lewis and Penn State 2005 Details Los Angeles ( UCLA ) Pauley Pavilion Pepperdine ( 25 -- 2 ) 3 -- 2 UCLA Ohio State and Penn State 2006 Details University Park , Pennsylvania ( Penn State ) Rec Hall UCLA ( 26 -- 12 ) 3 -- 0 Penn State UC Irvine and IPFW 2007 Details Columbus , Ohio ( Ohio State ) St. John Arena UC Irvine ( 29 -- 5 ) 3 -- 1 IPFW Penn State and Pepperdine 2008 Details Irvine , California ( UC Irvine ) Bren Events Center Penn State ( 30 -- 1 ) 3 -- 1 Pepperdine Long Beach State and Ohio State 2009 Details Provo , Utah ( BYU ) Smith Fieldhouse UC Irvine ( 27 -- 5 ) 3 -- 2 USC ( 21 -- 11 ) Ohio State and Penn State Details Stanford , California ( Stanford ) Maples Pavilion Stanford ( 24 -- 6 ) 3 -- 0 Penn State ( 24 -- 8 ) Cal State Northridge and Ohio State 2011 Details University Park , Pennsylvania ( Penn State ) Rec Hall Ohio State ( 26 -- 6 ) 3 -- 2 UC Santa Barbara ( 18 -- 15 ) Penn State and USC 2012 Details Los Angeles ( USC ) Galen Center UC Irvine ( 26 -- 5 ) 3 -- 0 USC ( 24 -- 6 ) Lewis and Penn State 2013 Details Los Angeles ( UCLA ) Pauley Pavilion UC Irvine ( 25 -- 7 ) 3 -- 0 BYU ( 26 -- 5 ) Loyola Chicago and Penn State 2014 Details Chicago ( Loyola Chicago ) Gentile Arena Loyola Chicago ( 29 - 1 ) 3 - 1 Stanford ( 24 - 9 ) 3rd -- BYU and Penn State 5th -- Lewis and Erskine 2015 Details Stanford , California ( Stanford ) Maples Pavilion Loyola Chicago ( 28 - 2 ) 3 - 2 Lewis ( 27 - 4 ) 3rd -- UC Irvine and Penn State 5th -- Hawaii and Pfeiffer 2016 Details University Park , Pennsylvania ( Penn State ) Rec Hall Ohio State ( 31 - 2 ) 3 - 0 BYU ( 27 - 4 ) 3rd -- UCLA and Long Beach State 5th -- Erskine and George Mason 2017 Details Columbus , Ohio ( Ohio State ) St. John Arena Ohio State ( 32 -- 2 ) 3 - 0 BYU ( 26 - 5 ) 3rd -- Hawaii and Long Beach State 5th -- Barton and Penn State 2018 Details Los Angeles ( UCLA ) Pauley Pavilion 2019 Details Long Beach , California ( Long Beach State ) The Pyramid 2020 Details Fairfax , Virginia ( George Mason ) EagleBank Arena 2021 Details Columbus , Ohio ( Ohio State ) Covelli Arena 2022 Details Los Angeles ( UCLA ) Pauley Pavilion
  Fact 1.0: In 1970, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.1: In 1970, UCLA (24-1) won the final 3-0 over runner-up Long Beach State.
  Fact 1.2: In 1970, third place went to UC Santa Barbara, with a third-place score of 2-0.
  Fact 1.3: In 1970, fourth place went to Ball State.
  Fact 1.4: In 1971, UCLA (29-1) won the final 3-2 over runner-up UC Santa Barbara.
  Fact 1.5: In 1971, third place went to Ball State, with a third-place score of 2-0.
  Fact 1.6: In 1971, fourth place went to Springfield.
  Fact 1.7: In 1972, the championship was held in Muncie, Indiana (host Ball State) at Irving Gymnasium.
  Fact 1.8: In 1972, UCLA (27-7) won the final 3-2 over runner-up San Diego State.
  Fact 1.9: In 1972, third place went to Ball State, with a third-place score of 2-0.
  Fact 1.10: In 1972, fourth place went to UC Santa Barbara.
  Fact 1.11: In 1973, the championship was held in San Diego (host San Diego State) at Peterson Gym.
  Fact 1.12: In 1973, San Diego State (21-5) won the final 3-1 over runner-up Long Beach State.
  Fact 1.13: In 1973, third place went to Ball State, with a third-place score of 2-0.
  Fact 1.14: In 1973, fourth place went to Army.
  Fact 1.15: In an unlabeled row after 1973, the championship was held in Santa Barbara, California (host UCSB) at Robertson Gymnasium.
  Fact 1.16: In that unlabeled row, UCLA (30-5) won the final 3-2 over runner-up UC Santa Barbara.
  Fact 1.17: In that unlabeled row, third place went to Ball State, with a third-place score of 2-1.
  Fact 1.18: In that unlabeled row, fourth place went to Springfield.
  Fact 1.19: In an unlabeled row after the Santa Barbara row, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.20: In that unlabeled row, UCLA (27-8) won the final 3-1 over runner-up UC Santa Barbara.
  Fact 1.21: In that unlabeled row, third place went to Ohio State, with a third-place score of 2-0.
  Fact 1.22: In that unlabeled row, fourth place went to Yale.
  Fact 1.23: In 1976, the championship was held in Muncie, Indiana (host Ball State) at Irving Gymnasium.
  Fact 1.24: In 1976, UCLA (15-2) won the final 3-0 over runner-up Pepperdine.
  Fact 1.25: In 1976, third place went to Ohio State, with a third-place score of 2-0.
  Fact 1.26: In 1976, fourth place went to Springfield.
  Fact 1.27: In 1977, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.28: In 1977, USC (18-1) won the final 3-1 over runner-up Ohio State.
  Fact 1.29: In 1977, third place went to Pepperdine, with a third-place score of 2-0.
  Fact 1.30: In 1977, fourth place went to Rutgers-Newark.
  Fact 1.31: In 1978, the championship was held in Columbus, Ohio (host Ohio State) at St. John Arena.
  Fact 1.32: In 1978, Pepperdine (21-4) won the final 3-2 over runner-up UCLA.
  Fact 1.33: In 1978, third place went to Ohio State, with a third-place score of 2-0.
  Fact 1.34: In 1978, fourth place went to Rutgers-Newark.
  Fact 1.35: In 1979, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.36: In 1979, UCLA (30-0) won the final 3-1 over runner-up USC.
  Fact 1.37: In 1979, third place went to Rutgers-Newark, with a third-place score of 3-2.
  Fact 1.38: In 1979, fourth place went to Ball State.
  Fact 1.39: In 1980, the championship was held in Muncie, Indiana (host Ball State) at Irving Gymnasium.
  Fact 1.40: In 1980, USC (22-6) won the final 3-1 over runner-up UCLA.
  Fact 1.41: In 1980, third place went to Ohio State, with a third-place score of 3-0.
  Fact 1.42: In 1980, fourth place went to Rutgers-Newark.
  Fact 1.43: In 1981, the championship was held in Santa Barbara, California (host UCSB) at the UCSB Events Center.
  Fact 1.44: In 1981, UCLA (32-3) won the final 3-2 over runner-up USC.
  Fact 1.45: In 1981, third place went to Penn State, with a third-place score of 3-1.
  Fact 1.46: In 1981, fourth place went to Ohio State.
  Fact 1.47: In 1982, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.48: In 1982, UCLA (29-0) won the final 3-0 over runner-up Penn State.
  Fact 1.49: In 1982, third place went to USC, with a third-place score of 2-1.
  Fact 1.50: In 1982, fourth place went to Ohio State.
  Fact 1.51: In an unlabeled row, the championship was held in Columbus, Ohio (host Ohio State) at St. John Arena.
  Fact 1.52: In that unlabeled row, UCLA (27-4) won the final 3-0 over runner-up Pepperdine.
  Fact 1.53: In that unlabeled row, third place went to Ohio State, with a third-place score of 3-1.
  Fact 1.54: In that unlabeled row, fourth place went to Penn State.
  Fact 1.55: In 1984, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.56: In 1984, UCLA (38-0) won the final 3-1 over runner-up Pepperdine.
  Fact 1.57: In 1984, third place went to George Mason, with a third-place score of 3-0.
  Fact 1.58: In 1984, fourth place went to Ball State.
  Fact 1.59: In 1985, Pepperdine (25-2) won the final 3-2 over runner-up USC.
  Fact 1.60: In 1985, third place went to George Mason, with a third-place score of 3-0.
  Fact 1.61: In 1985, fourth place went to Ball State.
  Fact 1.62: In 1986, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.63: In 1986, Pepperdine (22-7) won the final 3-2 over runner-up USC.
  Fact 1.64: In 1986, third place went to Penn State, with a third-place score of 3-0.
  Fact 1.65: In 1986, fourth place went to Ohio State.
  Fact 1.66: In an unlabeled row, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.67: In that unlabeled row, UCLA (28-3) won the final 3-0 over runner-up USC.
  Fact 1.68: In that unlabeled row, third place went to Penn State, with a third-place score of 3-0.
  Fact 1.69: In that unlabeled row, fourth place went to Ohio State.
  Fact 1.70: In 1988, the championship was held in Fort Wayne, Indiana (host IPFW) at ACWMC.
  Fact 1.71: In 1988, USC (34-4) won the final 3-2 over runner-up UC Santa Barbara.
  Fact 1.72: In 1988, third place went to Ball State, with a third-place score of 3-1.
  Fact 1.73: In 1988, fourth place went to George Mason.
  Fact 1.74: In 1989, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.75: In 1989, UCLA (29-5) won the final 3-1 over runner-up Stanford.
  Fact 1.76: In 1989, third place went to Penn State, with a third-place score of 3-0.
  Fact 1.77: In 1989, fourth place went to Ball State.
  Fact 1.78: In 1990, the championship was held in Fairfax, Virginia (host George Mason) at Patriot Center.
  Fact 1.79: In 1990, USC (26-7) won the final 3-1 over runner-up Long Beach State.
  Fact 1.80: In 1990, third place went to Ball State, with a third-place score of 3-1.
  Fact 1.81: In 1990, fourth place went to Rutgers-Newark.
  Fact 1.82: In 1991, the championship was held in Honolulu, HI (host Hawaii) at Neal S. Blaisdell Center.
  Fact 1.83: In 1991, Long Beach State (31-4) won the final 3-1 over runner-up USC.
  Fact 1.84: In 1991, third place went to IPFW, with a third-place score of 3-1.
  Fact 1.85: In 1991, fourth place went to Penn State.
  Fact 1.86: In 1992, the championship was held in Muncie, Indiana (host Ball State) at John E. Worthen Arena.
  Fact 1.87: In 1992, Pepperdine (24-4) won the final 3-0 over runner-up Stanford.
  Fact 1.88: In 1992, third place went to Penn State, with a third-place score of 3-0.
  Fact 1.89: In 1992, fourth place went to IPFW.
  Fact 1.90: In 1993, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.91: In 1993, UCLA (24-3) won the final 3-0 over runner-up Cal State Northridge.
  Fact 1.92: In 1993, third place went to Penn State, with a third-place score of 3-2.
  Fact 1.93: In 1993, fourth place went to Ohio State.
  Fact 1.94: In 1994, the championship was held in Fort Wayne, Indiana (host IPFW) at ACWMC.
  Fact 1.95: In 1994, Penn State (26-3) won the final 3-2 over runner-up UCLA.
  Fact 1.96: In 1994, third place went to Ball State, with a third-place score of 3-0.
  Fact 1.97: In 1994, fourth place went to IPFW.
  Fact 1.98: In 1995, the championship was held in Springfield, Massachusetts (host Springfield) at Springfield Civic Center.
  Fact 1.99: In 1995, UCLA (31-1) won the final 3-0 over runner-up Penn State.
  Fact 1.100: In 1995, third place went to Ball State, with a third-place score of 3-1.
  Fact 1.101: In 1995, fourth place went to Hawaii.
  Fact 1.102: In an unlabeled row between 1995 and 1997, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.103: In that unlabeled row, UCLA (26-5) won the final 3-2 over runner-up Hawaii.
  Fact 1.104: In that unlabeled row, Lewis and Penn State are listed as the remaining finishers, with no score.
  Fact 1.105: In 1997, the championship was held in Columbus, Ohio (host Ohio State) at St. John Arena.
  Fact 1.106: In 1997, Stanford (27-4) won the final 3-2 over runner-up UCLA.
  Fact 1.107: In 1997, Ball State and Penn State are listed as the remaining finishers, with no score.
  Fact 1.108: In 1998, the championship was held in Honolulu, HI (host Hawaii) at Stan Sheriff Center.
  Fact 1.109: In 1998, UCLA (28-4) won the final 3-0 over runner-up Pepperdine.
  Fact 1.110: In 1998, Lewis and Princeton are listed as the remaining finishers, with no score.
  Fact 1.111: In 1999, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.112: In 1999, BYU (30-1) won the final 3-0 over runner-up Long Beach State.
  Fact 1.113: In 1999, IPFW and Penn State are listed as the remaining finishers, with no score.
  Fact 1.114: In 2000, the championship was held in Fort Wayne, Indiana (host IPFW) at ACWMC.
  Fact 1.115: In 2000, UCLA (29-5) won the final 3-0 over runner-up Ohio State.
  Fact 1.116: In 2000, Penn State and Pepperdine are listed as the remaining finishers, with no score.
  Fact 1.117: In 2001, the championship was held in Long Beach, California (host Long Beach State) at The Pyramid.
  Fact 1.118: In 2001, BYU (23-4) won the final 3-0 over runner-up UCLA.
  Fact 1.119: In 2001, Ohio State and Penn State are listed as the remaining finishers, with no score.
  Fact 1.120: In 2002, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.121: In 2002, Hawaii (24-8), marked with a dagger, won the final 3-1 over runner-up Pepperdine.
  Fact 1.122: In 2002, Ball State and Penn State are listed as the remaining finishers, with no score.
  Fact 1.123: In 2003, the championship was held in Long Beach, California (host Long Beach State) at The Pyramid.
  Fact 1.124: In 2003, Lewis (29-6), marked with a dagger, won the final 3-2 over runner-up BYU.
  Fact 1.125: In 2003, Penn State and Pepperdine are listed as the remaining finishers, with no score.
  Fact 1.126: In an unlabeled row between 2003 and 2005, the championship was held in Honolulu, HI (host Hawaii) at Stan Sheriff Center.
  Fact 1.127: In that unlabeled row, BYU (29-4) won the final 3-2 over runner-up Long Beach State.
  Fact 1.128: In that unlabeled row, Lewis and Penn State are listed as the remaining finishers, with no score.
  Fact 1.129: In 2005, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.130: In 2005, Pepperdine (25-2) won the final 3-2 over runner-up UCLA.
  Fact 1.131: In 2005, Ohio State and Penn State are listed as the remaining finishers, with no score.
  Fact 1.132: In 2006, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.133: In 2006, UCLA (26-12) won the final 3-0 over runner-up Penn State.
  Fact 1.134: In 2006, UC Irvine and IPFW are listed as the remaining finishers, with no score.
  Fact 1.135: In 2007, the championship was held in Columbus, Ohio (host Ohio State) at St. John Arena.
  Fact 1.136: In 2007, UC Irvine (29-5) won the final 3-1 over runner-up IPFW.
  Fact 1.137: In 2007, Penn State and Pepperdine are listed as the remaining finishers, with no score.
  Fact 1.138: In 2008, the championship was held in Irvine, California (host UC Irvine) at Bren Events Center.
  Fact 1.139: In 2008, Penn State (30-1) won the final 3-1 over runner-up Pepperdine.
  Fact 1.140: In 2008, Long Beach State and Ohio State are listed as the remaining finishers, with no score.
  Fact 1.141: In 2009, the championship was held in Provo, Utah (host BYU) at Smith Fieldhouse.
  Fact 1.142: In 2009, UC Irvine (27-5) won the final 3-2 over runner-up USC (21-11).
  Fact 1.143: In 2009, Ohio State and Penn State are listed as the remaining finishers, with no score.
  Fact 1.144: In an unlabeled row between 2009 and 2011, the championship was held in Stanford, California (host Stanford) at Maples Pavilion.
  Fact 1.145: In that unlabeled row, Stanford (24-6) won the final 3-0 over runner-up Penn State (24-8).
  Fact 1.146: In that unlabeled row, Cal State Northridge and Ohio State are listed as the remaining finishers, with no score.
  Fact 1.147: In 2011, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.148: In 2011, Ohio State (26-6) won the final 3-2 over runner-up UC Santa Barbara (18-15).
  Fact 1.149: In 2011, Penn State and USC are listed as the remaining finishers, with no score.
  Fact 1.150: In 2012, the championship was held in Los Angeles (host USC) at Galen Center.
  Fact 1.151: In 2012, UC Irvine (26-5) won the final 3-0 over runner-up USC (24-6).
  Fact 1.152: In 2012, Lewis and Penn State are listed as the remaining finishers, with no score.
  Fact 1.153: In 2013, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.154: In 2013, UC Irvine (25-7) won the final 3-0 over runner-up BYU (26-5).
  Fact 1.155: In 2013, Loyola Chicago and Penn State are listed as the remaining finishers, with no score.
  Fact 1.156: In 2014, the championship was held in Chicago (host Loyola Chicago) at Gentile Arena.
  Fact 1.157: In 2014, Loyola Chicago (29-1) won the final 3-1 over runner-up Stanford (24-9).
  Fact 1.158: In 2014, BYU and Penn State are listed as third place.
  Fact 1.159: In 2014, Lewis and Erskine are listed as fifth place.
  Fact 1.160: In 2015, the championship was held in Stanford, California (host Stanford) at Maples Pavilion.
  Fact 1.161: In 2015, Loyola Chicago (28-2) won the final 3-2 over runner-up Lewis (27-4).
  Fact 1.162: In 2015, UC Irvine and Penn State are listed as third place.
  Fact 1.163: In 2015, Hawaii and Pfeiffer are listed as fifth place.
  Fact 1.164: In 2016, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.165: In 2016, Ohio State (31-2) won the final 3-0 over runner-up BYU (27-4).
  Fact 1.166: In 2016, UCLA and Long Beach State are listed as third place.
  Fact 1.167: In 2016, Erskine and George Mason are listed as fifth place.
  Fact 1.168: In 2017, the championship was held in Columbus, Ohio (host Ohio State) at St. John Arena.
  Fact 1.169: In 2017, Ohio State (32-2) won the final 3-0 over runner-up BYU (26-5).
  Fact 1.170: In 2017, Hawaii and Long Beach State are listed as third place.
  Fact 1.171: In 2017, Barton and Penn State are listed as fifth place.
  Fact 1.172: In 2018, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.173: In 2019, the championship was held in Long Beach, California (host Long Beach State) at The Pyramid.
  Fact 1.174: In 2020, the championship was held in Fairfax, Virginia (host George Mason) at EagleBank Arena.
  Fact 1.175: In 2021, the championship was held in Columbus, Ohio (host Ohio State) at Covelli Arena.
  Fact 1.176: In 2022, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.

Retrieved items:
<item 1>
NCAA Men's National Collegiate Volleyball Championship
2 - seed UC Irvine defeated No. 3 - seed Loyola - Chicago 3 -- 0 ; No. 1 - seed BYU defeated No. 4 - seed Penn State 3 -- 0 May 4 , 2013 -- National
Championship ( 6 p.m. PT ) at Pauley Pavilion , Los Angeles , ESPNU : UC Irvine defeated BYU 3 - 0 ( 25 - 23 , 25 - 22 , 26 - 24 ) May 4 , 2013 -- Game Notes :
UC Irvine head coach David Kniffin became just the second coach in NCAA men 's volleyball history to win a national title in his first season ; 6,295 attended
the title game May 4 , 2013 -- All - Tournament Team : Connor Hughes , who had 11 kills in the title game for UC Irvine ( Most Outstanding Player ) ; Chris
Austin , UC Irvine ; Michael Brinkley , UC Irvine Collin Mehring , UC Irvine ; Kevin Tillie , UC Irvine ; Ben Patch , BYU ; Taylor Sander , BYU Semi-Finals
Thursday , May 2 , 2013 Pauley Pavilion , Los Angeles Championship Saturday ,
</item 1>

<item 2>
The NCAA men’s volleyball champions, 1994–2007, were: 1994 Penn State (3–2 over UCLA); 1995 UCLA (3–0 Penn State); 1996 UCLA (3–2 Hawaii); 1997 Stanford (3–2
UCLA); 1998 UCLA (3–0 Pepperdine); 1999 BYU (3–0 Long Beach State); 2000 UCLA (3–0 Ohio State); 2001 BYU (3
</item 2>

<item 3>
At the 2011 NCAA men’s volleyball semifinals at Rec Hall in University Park, Pennsylvania, UC Santa Barbara beat top-seeded Southern California 3–1, while Ohio
State defeated top-seeded Penn State 3–1. In the May 7 championship, Ohio State rallied past UCSB 3–2 (20–25, 25–20, 25–19, 22–25, 15–9). The 2012 selections
were scheduled for April
</item 3>

<item 4>
NCAA Men's National Collegiate Volleyball Championship
California - based universities have dominated the men 's volleyball national championship ; Loyola Chicago , Penn State , Ohio State and BYU are the only
non-California universities to have won the National Collegiate championship ; Hawaii and Lewis also won the championship tournament , but had their victories
vacated due to NCAA rules violations . Only seven non-California universities have participated in the National Collegiate championship match ( Loyola , BYU ,
Penn State , Ohio State , IPFW , Hawaii , and Lewis ) , although other universities such as Princeton and Ball State have participated in the final four . Only
three finals have involved two non-California schools : the 2003 final , when Lewis defeated BYU but had its win vacated ; the 2015 final , in which Loyola
defeated Lewis ; and the 2016 final , when Ohio State defeated BYU . UCLA , Southern California , Penn State , Stanford , and Long Beach State are the only
schools in Division I to have won an NCAA national championship in both men and women 's volleyball .
</item 4>

<item 5>
NCAA Men's National Collegiate Volleyball Championship
The six teams were seeded according to the same methods used to seed the teams in previous tournaments , with the top two seeds receiving byes into the Final
Four , and the third seed facing the sixth seed and the fourth seed facing the fifth seed in the quarterfinals . Apr. 29 : Quarterfinals ( # 3 vs. # 6 seed ; #
4 vs. # 5 seed ) May 1 : Semifinals ( # 1 vs. # 4 - # 5 winner ; # 2 vs. # 3 - # 6 winner ) May 3 : NCAA Championship Quarterfinals Tuesday , April 29 , 2014
Gentile Arena , Chicago Semifinals Thursday , May 1 , 2014 Gentile Arena , Chicago Championship Saturday , May 3 , 2014 Gentile Arena ,
</item 5>

<item 6>
NCAA Men's National Collegiate Volleyball Championship
Contents ( hide ) 1 Competition structure 2 Division I participation 3 Champions 3.1 Team titles 4 Past tournaments 4.1 2011 4.2 2012 4.3 2013 4.4 2014 4.5 2015
4.6 2016 5 See also 6 Notes Competition structure ( edit ) Main article : List of NCAA men 's volleyball schools Before the 2011 -- 12 school year ( 2012
championship ) , men 's volleyball did not have an official divisional structure ; even now , that structure is truncated . The National Collegiate Championship
remains as the NCAA 's top - level championship , but Division III members now have their own championship , officially known as the NCAA Division III Men 's
Volleyball Championship . With the introduction of an official Division III championship , schools in that division are no longer eligible for the National
Collegiate Championship . The last exception was Rutgers -- Newark , whose men 's volleyball program had been a grandfathered scholarship program , and could
compete for the National Collegiate Championship through 2014 .
</item 6>

<item 7>
NCAA Men's National Collegiate Volleyball Championship
Gender Equity -- Boys ' and Mens ' Volleyball Participation Continues to Lag , April 2009 Jump up ^
http://fs.ncaa.org/Docs/stats/m_volleyball_champs_records/2012/d1/2012d1mvbchamp.pdf Jump up ^ UC Irvine defeats BYU in three sets to claim consecutive national
title , NCAA.com , May 5 , 2013 Jump up ^ Loyola repeats as men 's NCAA volleyball national champions , Chicago Tribune , May 10 , 2015 Jump up ^ NCAA Tourney
to have 2 play - in matches starting in 2014 , Off the Block , October 23 , 2013 NCAA Men 's National Collegiate Volleyball Championship Tournaments 1970 1971
1972 1973 1976 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006
</item 7>

<item 8>
NCAA Men's National Collegiate Volleyball Championship
The six teams were seeded according to the same methods used to seed the four teams in previous tournaments ; the top two seeds received byes into the Final
Four , while the third seed faced the sixth seed and the fourth seed faced the fifth seed in the quarterfinals . May 5 : Quarterfinals ( # 3 vs. # 6 seed ; # 4
vs. # 5 seed ) May 7 : Semifinals ( # 1 vs. # 4 - # 5 winner ; # 2 vs. # 3 - # 6 winner ) May 9 : NCAA Championship Quarterfinals Tuesday , May 5 , 2015 Maples
Pavilion , Stanford , California Semifinals Thursday , May 7 , 2015 Maples Pavilion , Stanford , California Championship Saturday , May 9 , 2015 Maples Pavilion
, Stanford ,
</item 8>

<item 9>
The NCAA men’s volleyball championship lists Penn State and Ohio State as 3–0 winners over BYU in consecutive tournaments: Penn State at Rec Hall, then Ohio
State at St. John Arena in 2017. The 2017 third-place teams were Hawaii and Long Beach State; fifth-place teams were Barton and Penn State. Later sites included
UCLA, Long Beach State, George Mason, and Ohio State. The 2022 title was vacated for NCAA violations. Champions have come from 13
</item 9>

<item 10>
NCAA Men's National Collegiate Volleyball Championship
2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 National Collegiate Athletic Association NCAA Awards Hall of Champions
Conferences Division I Institutions Athletic directors Baseball Championship CWS Basketball Men Women Cross Country Men Women Field hockey Championship Football
FBS FCS Golf Men Women Ice hockey Men Women Lacrosse Men Women Rowing Women Soccer Men Women Softball Championship WCWS Swimming & Diving Men Women Tennis Men
Women Track and Field Men 's indoor and outdoor Women 's indoor and outdoor Volleyball Men Women Wrestling Championship Division II Institutions Baseball
Championship Basketball Men Women Cross Country Men Women Field hockey Championship Football Championship Golf Men Women Gymnastics Men Women Ice hockey Men
Lacrosse Men Women Rowing Women Soccer Men Women Softball Championship / WCWS Swimming & Diving Men Women Tennis Men Women Track and Field Men 's indoor and
outdoor Women 's indoor and outdoor Volleyball Women Wrestling Championship Division III Institutions Baseball Championship Basketball Men Women Cross Country
Men Women Field hockey Championship Football Championship Golf Men Women Ice hockey Men Women Lacrosse Men Women Rowing Women Soccer Men Women Softball
</item 10>

<item 11>
Both the 2014 and 2015 NCAA men’s volleyball championships featured six seeded teams. Seeds 1 and 2 received semifinal byes; seeds 3–6 and 4–5 met in
quarterfinals, with winners advancing to face the top seeds. The 2014 tournament ran April 29–May 3 at Gentile Arena in Chicago; the 2015 tournament ran May 5–9
at Maples Pavilion, Stanford, California.
</item 11>

<item 12>
NCAA Men's National Collegiate Volleyball Championship
Champions ( edit ) NCAA Men 's National Collegiate Volleyball Championship Year Site ( Host ) Host Arena Final Third Place Final / Other participants Winner
Score Runner - up Third Place Score Fourth Place 1970 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 24 -- 1 ) 3 -- 0 Long Beach State UC Santa Barbara 2
-- 0 Ball State 1971 Details UCLA ( 29 -- 1 ) 3 -- 2 UC Santa Barbara Ball State 2 -- 0 Springfield 1972 Details Muncie , Indiana ( Ball State ) Irving
Gymnasium UCLA ( 27 -- 7 ) 3 -- 2 San Diego State Ball State 2 -- 0 UC Santa Barbara 1973 Details San Diego ( San Diego State ) Peterson Gym San Diego State (
21 -- 5 ) 3 -- 1 Long Beach State Ball State 2 -- 0 Army Details Santa Barbara ,
</item 12>

<item 13>
NCAA Men's National Collegiate Volleyball Championship
Stanford , California Championship Saturday , May 9 , 2015 Maples Pavilion , Stanford , California Lewis ( 3 ) 25 22 25 25 Hawaii ( 1 ) 22 20 25 25 5 Penn State
( 1 ) 20 25 16 20 5 Penn State ( 3 ) 25 25 17 27 Lewis ( 2 ) 25 23 15 27 21 Loyola ( Chicago ) ( 3 ) 21 25 25 25 23 UC Irvine ( 0 ) 22 19 17 Loyola ( Chicago )
( 3 ) 25 33 25 Loyola ( Chicago ) ( 3 ) 25 25 25 6 Pfeiffer ( 0 ) 20 31 15 2016 ( edit ) Main article : 2016 NCAA Men 's National Collegiate Volleyball
Tournament See also ( edit ) NCAA Division III Men 's Volleyball Championship NCAA Women 's Volleyball Championship List of NCAA men 's volleyball schools
Pre-NCAA Intercollegiate Volleyball Champions Notes ( edit ) Jump up ^ Athletic Business ,
</item 13>

<item 14>
NCAA Men's National Collegiate Volleyball Championship
-- 5 championships , -- 4 championships , -- 3 championships , -- 2 championships , -- 1 championship School # Year won UCLA 19 1970 , 1971 , 1972 , 1974 , 1975
, 1976 , 1979 , 1981 , 1982 , 1983 , 1984 , 1987 , 1989 , 1993 , 1995 , 1996 , 1998 , 2000 , 2006 Pepperdine 5 1978 , 1985 , 1986 , 1992 , 2005 Southern
California 1977 , 1980 , 1988 , 1990 UC Irvine 2007 , 2009 , 2012 , 2013 Ohio State 2011 , 2016 , 2017 BYU 1999 , 2001 , 2004 Penn State 1994 , 2008 Stanford
1997 , 2010 Loyola Chicago 2014 , 2015 Vacated 2002 , 2003 Long Beach State 1991 San Diego State 1973 Past tournaments ( edit ) Historically ,
</item 14>

<item 15>
NCAA Men's National Collegiate Volleyball Championship
NCAA men 's national Collegiate volleyball championship - wikipedia NCAA men 's national Collegiate volleyball championship Jump to : navigation , search NCAA
Men 's National Collegiate Volleyball Championship Sport College indoor volleyball Founded 1970 No. of teams 6 ( as of 2014 ) Country United States Most recent
champion ( s ) Ohio State 2 ( 3 ) TV partner ( s ) ESPNU Official website NCAA.com The NCAA Men 's National Collegiate Volleyball Championship was , before 2012
, the only tournament that determined the NCAA championship of American college men 's volleyball . It remains the NCAA 's top - level men 's volleyball
championship , following the 2012 establishment of a Division III championship . In the past , schools from the Pacific Coast region have dominated this sport ,
in particular UCLA with coach Al Scates leading the program to 19 NCAA titles ( more than any other coach ) . However , in recent years midwest teams have made
their presence know in men 's volleyball , winning 5 of the last 10 national championships . Ohio State leads the midwest in national championships , with 3
total national championships including the last two .
</item 15>

<item 16>
NCAA Men's National Collegiate Volleyball Championship
Pennsylvania ( Penn State ) Rec Hall Ohio State ( 26 -- 6 ) 3 -- 2 UC Santa Barbara ( 18 -- 15 ) Penn State and USC 2012 Details Los Angeles ( USC ) Galen
Center UC Irvine ( 26 -- 5 ) 3 -- 0 USC ( 24 -- 6 ) Lewis and Penn State 2013 Details Los Angeles ( UCLA ) Pauley Pavilion UC Irvine ( 25 -- 7 ) 3 -- 0 BYU ( 26
-- 5 ) Loyola Chicago and Penn State 2014 Details Chicago ( Loyola Chicago ) Gentile Arena Loyola Chicago ( 29 - 1 ) 3 - 1 Stanford ( 24 - 9 ) 3rd -- BYU and
Penn State 5th -- Lewis and Erskine 2015 Details Stanford , California ( Stanford ) Maples Pavilion Loyola Chicago ( 28 - 2 ) 3 - 2 Lewis ( 27 - 4 ) 3rd -- UC
Irvine and Penn State 5th -- Hawaii and Pfeiffer 2016 Details University Park ,
</item 16>

<item 17>
Founded in 1970, the NCAA men’s volleyball championship has been dominated by California programs, especially UCLA, which leads with 19 titles under coach Al
Scates. Champions have included Penn State, BYU, USC, Long Beach State, UC Irvine, Loyola and Midwest power Ohio State. Since 2014, six teams compete in
quarterfinals and semifinals at one site. Division III has held a separate championship since 2012; the 2022 title was vacated for NCAA
</item 17>

<item 18>
NCAA Men's National Collegiate Volleyball Championship
( But for Hawaii 's vacated 2002 title , it would have matched this feat with 3 NCAA and 1 AIAW women 's national championships . ) In addition , Stanford (
1996 -- 97 ) and Penn State ( 2007 -- 08 ) are the only universities whose men and women 's volleyball programs won the national championship in the same
academic year . The 2016 championship tournament took place from May 3 -- 7 at Rec Hall on the campus of Penn State . 2011 ( edit ) May 5 , 2011 -- UC Santa
Barbara def . Southern California , 29 - 27 , 24 - 26 , 25 - 15 , 25 - 18 ; Ohio State def . Penn St. , 25 - 18 , 24 - 26 , 25 - 22 , 25 - 23 May 7 , 2011 --
Ohio State def .
</item 18>

<item 19>
The NCAA Men’s National Collegiate Volleyball Championship is the top-level U.S. college men’s title tournament, founded in 1970. Since the Division III
championship began in 2012, DIII teams generally compete separately; Rutgers–Newark was grandfathered through 2014. California programs have historically
dominated, led by UCLA coach Al Scates’s 19 titles, though Midwest teams won five of the previous ten championships. Ohio State led the Midwest with three
titles, including the two
</item 19>

<item 20>
NCAA Men's National Collegiate Volleyball Championship
Pennsylvania ( Penn State ) Rec Hall Ohio State ( 31 - 2 ) 3 - 0 BYU ( 27 - 4 ) 3rd -- UCLA and Long Beach State 5th -- Erskine and George Mason 2017 Details
Columbus , Ohio ( Ohio State ) St. John Arena Ohio State ( 32 -- 2 ) 3 - 0 BYU ( 26 - 5 ) 3rd -- Hawaii and Long Beach State 5th -- Barton and Penn State 2018
Details Los Angeles ( UCLA ) Pauley Pavilion 2019 Details Long Beach , California ( Long Beach State ) The Pyramid 2020 Details Fairfax , Virginia ( George
Mason ) EagleBank Arena 2021 Details Columbus , Ohio ( Ohio State ) Covelli Arena 2022 Details Los Angeles ( UCLA ) Pauley Pavilion † Vacated due to NCAA
violations Team titles ( edit ) UCLA Pepperdine USC UC Irvine BYU Penn State Stanford Loyola Ohio State ⇙ Hawaii Lewis Long Beach State San Diego State Schools
with national championships -- 19 championships , -- 5 championships , -- 4 championships , -- 3 championships , -- 2 championships ,
</item 20>
=== END ITEM id=4e7b5f57f058c71e ===
