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

=== ITEM id=8890e811d8684d40 ===
Gold sentences and facts:
Sentence 0: A. planci has a very wide Indo - Pacific distribution . It is perhaps most common in Australia , but can occur at tropical and subtropical latitudes from the Red Sea and the east African coast across the Indian Ocean , and across the Pacific Ocean to the west coast of Central America . It occurs where coral reefs or hard coral communities occur in this region .
  Fact 0.0: A. planci has a very wide Indo-Pacific distribution.
  Fact 0.1: A. planci is perhaps most common in Australia.
  Fact 0.2: A. planci can occur at tropical and subtropical latitudes from the Red Sea.
  Fact 0.3: A. planci can occur at tropical and subtropical latitudes from the east African coast.
  Fact 0.4: A. planci can occur across the Indian Ocean.
  Fact 0.5: A. planci can occur across the Pacific Ocean to the west coast of Central America.
  Fact 0.6: A. planci occurs where coral reefs or hard coral communities occur in this region.

Retrieved items:
<item 1>
Crown-of-thorns starfish
1365 - 2486.2006. 01252. x . Jump up ^ Wilson , SK ; Dolman , AM ; Cheal , AJ ; Emslie , MJ Pratchett ; et al. ( 2009 ) . `` Maintenance of fish diversity on
disturbed coral reefs '' . Coral reefs. 28 ( 1 ) : 3 -- 14 . Bibcode : 2009CorRe ... 28 ... 3W . doi : 10.1007 / s00338 - 008 - 0431 - 2 . Jump up ^ Birkeland
and Lucas ( 1990 ) . Acanthaster planci : Major Management Problem of Coral Reefs . CRC Press . pp. 36 -- 40 . ISBN 0 - 8493 - 6599 - 6 . ^ Jump up to : Moran ,
PJ ( 1986 ) . `` The Acanthaster phenomenon '' . Oceanogr . Mar. Biol. Annu. Rev. 24 : 379 -- 480 .
</item 1>

<item 2>
Crown-of-thorns starfish
The spines , which are brittle , may also break off and become embedded in the tissue where they must be removed surgically . Saponins seem to occur throughout
the lifecycle of the crown - of - thorns starfish . The saponins in the eggs are similar to those in the adult tissues , and presumably these carry over to the
larvae . The mouthing behaviour of predators of juvenile starfish with rejection suggests the juveniles contain saponins . Behaviour ( edit ) Juveniles
concealed under coral rubble Feeding scars of white coral skeleton Feeding on branching Acropora coral Starfish ' competing ' for remaining live coral The adult
crown - of - thorns is a carnivorous predator that usually preys on reef coral polyps . It climbs onto a section of living coral colony using the large number
of tube feet on its oral surface and flexible body . It fits closely to the surface of the coral , even the complex surfaces of branching corals . It then
extrudes its stomach out through its mouth over the surface to virtually its own diameter . The stomach surface secretes digestive enzymes that allow the
starfish to absorb nutrients from the liquefied coral tissue .
</item 2>

<item 3>
Crown-of-thorns starfish
Crown - of - thorns starfish - wikipedia Crown - of - thorns starfish Jump to : navigation , search Crown - of - thorns starfish Scientific classification
Kingdom : Animalia Phylum : Echinodermata Class : Asteroidea Order : Valvatida Family : Acanthasteridae Genus : Acanthaster Species : Acanthaster planci
Binomial name Acanthaster planci ( Linnaeus , 1758 ) The crown - of - thorns starfish , Acanthaster planci , is a large , multiple - armed starfish that usually
preys upon hard , or stony , coral polyps ( Scleractinia ) . The crown - of - thorns starfish receives its name from venomous thorn - like spines that cover its
upper surface , resembling the biblical crown of thorns . It is one of the largest starfish in the world . A. planci has a very wide Indo - Pacific distribution
.
</item 3>

<item 4>
Crown-of-thorns starfish
ISBN 978 - 0 - 412 - 03541 - 8 . Jump up ^ Caso , M.J. ( 1974 ) . `` External morphology of Acanthaster planci ( Linnaeus ) '' . Journal of the Marine
Biological Associataion of India . 16 ( 1 ) : 83 -- 93 . Jump up ^ `` Crown of Thorns Starfish ( Acanthaster Planci ) . '' Crown of Thorns Starfish Videos ,
Photos and Facts . Web . 5 November 2014 . < http://www.arkive.org/crown-of-thorns-starfish/acanthaster-planci/ > . Jump up ^ Shedd , John G. ( 2006 ) . ``
Crown of Thorns Sea Star '' . Shedd Aquarium . Archived from the original on 2014 - 02 - 22 . Retrieved 2013 - 06 - 29 . ^ Jump up to : Lucas , J.S. ; Jones ,
M.M. ( 1976 ) .
</item 4>

<item 5>
Crown-of-thorns starfish
Its prehensile ability arises from the two rows of numerous tube feet that extend to the tip of each arm . In being multiple - armed , it has lost the five-fold
symmetry ( pentamerism ) typical of starfish , although it begins its life cycle with this symmetry . Adult crown - of - thorns starfish normally range in size
from 25 to 35 cm ( 9.8 to 13.8 in ) . They have up to 21 arms . Although the body of the crown of thorns has a stiff appearance , it is able to bend and twist
to fit around the contours of the corals on which it feeds . The underside of each arm has a series of closely fitting plates which form a groove and extend in
rows to the mouth . They are usually of subdued colours , pale brown to grey - green , but they may be garish with bright warning colours in some parts of their
wide range . The long , sharp spines on the sides of the starfish 's arms and upper ( aboral ) surface resemble thorns and create a crown - like shape , giving
the creature its name .
</item 5>

<item 6>
Crown-of-thorns starfish
00775630.167. 1 . Jump up ^ Kenchington , R ( 1978 ) . `` The crown - of - thorns crisis in Australia : A retrospective analysis '' . Environmental
Conservation. 5 ( 1 ) : 11 -- 20 . doi : 10.1017 / s0376892900005191 . Jump up ^ James , Peter ( 1976 ) . Requiem for the Reef . Brisbane : Foundation Press .
ISBN 0 - 9597383 - 0 - 4 . Jump up ^ Brown , and Willey ( 1972 ) . Crown of Thorns : The Death of the Great Barrier Reef ? . Angus and Robertson . ISBN 0 - 207
- 12390 - X . Jump up ^ Reichelt , RE ; Bradbury , RH ; Moran , P J. ( 1990 ) . `` The crown - of - thorns starfish , Acanthaster planci , on the Great Barrier
Reef '' . Mathematical and Computer Modelling.
</item 6>

<item 7>
Crown-of-thorns starfish
The spines are stiff and very sharp , and readily pierce through soft surfaces . Despite the battery of sharp spines on the aboral surface and blunt spines on
the oral surface , the crown - of - thorns starfish 's general body surface is membranous and soft . When the starfish is removed from the water , the body
surface ruptures and the body fluid leaks out , so the body collapses and flattens . The spines bend over and flatten , as well . They recover their shape when
reimmersed , if they are still alive . Taxonomy ( edit ) Family ( edit ) The family Acanthasteridae is monogeneric ; its position within the Asteroides is
unsettled . It is generally recognised as a distinctly isolated taxon . Recently , Blake concluded from comparative morphology studies of Acanthaster planci
that it has strong similarities with various members of the Oreasteridae . He transferred Acanthasteridae from the Spinulosida to the Valvatida and assigned it
a position near to the Oreasteridae , from which it appears to be derived .
</item 7>

<item 8>
Crown-of-thorns starfish
This article 's use of external links may not follow Wikipedia 's policies or guidelines . Please improve this article by removing excessive or inappropriate
external links , and converting useful links where appropriate into footnote references . ( March 2016 ) ( Learn how and when to remove this template message )
An overview of the crown - of - thorns starfish as observed on the Great Barrier Reef Current status of crown - of - thorns starfish on Australia 's Great
Barrier Reef History of outbreaks of crown - of - thorns starfish on Australia 's Great Barrier Reef since 1986 ( Animation ) Recent information on crown - of -
thorns starfish on Australia 's Great Barrier Reef Controlling crown - of - thorns starfish Crown - of - thorn outbreak simulation Microdocs : Crown - of -
thorns Acanthaster planci expedition 1969 to Eastern Caroline Islands An infographic relating to the crown - of - thorns starfish in the Great Barrier Reef
Crown of Thorns starfish 1971 Fathom magazine ( Australia ) Taxon identifiers Wd : Q26634 ADW : Acanthaster_planci ARKive : acanthaster - planci BioLib :
</item 8>

<item 9>
Crown-of-thorns starfish
ARKive : acanthaster - planci BioLib : 422188 EoL : 598484 Fossilworks : 100993 GBIF : 2271208 iNaturalist : 50915 ITIS : 157194 NCBI : 133434 WoRMS : 213289
NDL : 01030270 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Crown-of-thorns_starfish&oldid=814983736 '' Categories : Acanthasteridae Fauna of
Western Australia Animals described in 1758 Invasive echinoderm species Hidden categories : All articles with dead external links Articles with dead external
links from September 2010 CS1 maint : Multiple names : authors list CS1 errors : external links Articles needing more detailed references Articles with '
species ' microformats All articles with unsourced statements Articles with unsourced statements from March 2016 Wikipedia external links cleanup from March
2016 Wikipedia spam cleanup from March 2016 Talk Contents About Wikipedia Wikispecies Afrikaans Azərbaycanca Български Cebuano Čeština Deutsch Español Français
한국어
</item 9>

<item 10>
Crown-of-thorns starfish
It occurs where coral reefs or hard coral communities occur in this region . Contents ( hide ) 1 Description 2 Taxonomy 2.1 Family 2.2 Genus and species 2.3
Genetic studies 3 Biology 3.1 Toxins 3.2 Behaviour 3.3 Predators 4 Life - cycle 4.1 Gametes and embryos 4.2 Larval stages 4.3 Metamorphosis , development and
growth 4.4 Field observations of life - cycle 5 Ecology 5.1 Ecological impact on reefs 5.2 Population outbreaks 5.3 Causes of population outbreaks 6 Population
control 7 References 8 External links Description ( edit ) Unusual brightly coloured crown - of - thorns starfish , Thailand The body form of the crown - of -
thorns starfish is fundamentally the same as that of a typical starfish , with a central disk and radiating arms . Its special traits , however , include being
disc - shaped , multiple - armed , flexible , prehensile , and heavily spined , and having a large ratio of stomach surface to body mass .
</item 10>
=== END ITEM id=8890e811d8684d40 ===

=== ITEM id=ea0fa545b324e6c5 ===
Gold sentences and facts:
Sentence 0: Inner Secrets is the ninth studio album by Santana.
  Fact 0.0: Inner Secrets is a studio album by Santana.
  Fact 0.1: Inner Secrets is Santana's ninth studio album.
Sentence 1: Carlos Santana    (born July 20, 1947) is a Mexican and American musician who first became famous in the late 1960s and early 1970s with his band, Santana, which pioneered a fusion of rock and Latin American music.
  Fact 1.0: Carlos Santana was born on July 20, 1947.
  Fact 1.1: Carlos Santana is a Mexican musician.
  Fact 1.2: Carlos Santana is an American musician.
  Fact 1.3: Carlos Santana first became famous in the late 1960s and early 1970s.
  Fact 1.4: Carlos Santana first became famous with his band Santana.
  Fact 1.5: The band Santana pioneered a fusion of rock and Latin American music.

Retrieved items:
<item 1>
The V.I.P.s (band)
That album was published in 1967 on Liberty Records and contained only five songs from two minutes to more than 15 minutes of psychedelic and almost meditative
state kind of music.
</item 1>

<item 2>
Far Side Virtual
Far Side Virtual is the thirtieth studio album by the American electronic musician James Ferraro, released on October 25, 2011 by the record label Hippos in
Tanks.

 First conceived as a series of ringtones, the album marked Ferraro's transition from his previous lo-fi recording approach to a sharply produced, electronic
aesthetic that deliberately evokes sources such as elevator music, corporate mood music, easy-listening, and outdated computer sound design.

 The album has been interpreted as engaging with themes such as hyperreality, disposable consumer culture, 1990s retro-futurism, advertising, and musical
kitsch.
</item 2>

<item 3>
&quot;Happy&quot; in Galoshes
"Happy" in Galoshes is the second solo album by American rock singer Scott Weiland.

 Weiland, known for his roles as the lead singer in Stone Temple Pilots and Velvet Revolver, released his first album, "12 Bar Blues" in 1998.

 Ten years later, ""Happy" in Galoshes" served as the official follow-up.

 Two versions have been released, a single disc and double disc deluxe version—the deluxe edition offers a second disc of 10 extra tracks.

 The album was released November 25, 2008 on Weiland's own Softdrive Records.

 Produced by Doug Grean and Scott Weiland, with select tracks recorded by Steve Albini, the album features guest appearances by Paul Oakenfold and No Doubt
members Adrian Young, Tony Kanal, and Tom Dumont.

 Oakenfold appears on a cover of David Bowie's "Fame."

 Weiland has cited Bowie as one of his main influences.
</item 3>

<item 4>
Inner Secrets
Inner Secrets is the ninth studio album by Santana.

 It was released in 1978 and marks the start of the phase of Santana's career where he moved away from the fusion of Latin, jazz, rock and blues that marked his
previous records and began to move towards an album-oriented rock direction.

 As such, the album's quality is widely disputed among fans. "

Stormy" and "One Chain (Don't Make No Prison)" were both hit singles.

 In The Netherlands "Well All Right" was released as a single and reached #22 in the top 40.
</item 4>

<item 5>
The Secret (Vib Gyor EP)
The Secret EP is the EP from the Leeds band Vib Gyor.

 It was released on 5 March 2007, and is the follow-up to their well-received debut single, "Fallen".

 It was recorded in Bath and produced by Paul Corkett.

 It also has a hidden fifth instrumental track - which the band recently revealed was called <:.

~.

:>
</item 5>

<item 6>
Peepshow (album)
Peepshow is the ninth studio album by English alternative rock band Siouxsie and the Banshees, released in September 1988 on Polydor.

 It was their first record as a quintet.

 With the arrival of multi-instrumentalist Martin McCarrick (known for his work as part of 4AD's This Mortal Coil), the group recorded a multifaceted album with
a variety of influences.

 Including the singles "Peek-a-Boo" and "The Last Beat of My Heart", the record was a commercial success, peaking at No. 68 on the "Billboard" 200 chart in the
week of 3 December 1988.

 It spent a total of 20 weeks on that chart.
</item 6>

<item 7>
Hot Streets
Hot Streets is the tenth studio album (twelfth overall) by the American band Chicago, released in 1978.

 In many ways, "Hot Streets" marked the beginning of a new era for the band, turning to disco music, a move which would be derided in retrospect.

 It was also the band's first album with all-new material released since their second that didn't have a numbered title.

 It was also the first album not to feature original guitarist/vocalist Terry Kath, who died from an accidental self-inflicted gunshot wound in January 1978.

 He was replaced by Donnie Dacus on this album.
</item 7>

<item 8>
Afrodiziak
In 1984 and 1985 they performed on Madness's albums "Keep Moving" and "Mad Not Mad" respectively, also appearing in the video for the Madness single "Sweetest
Girl".

 Also in 1985, they performed backing vocals on the first two songs on Howard Jones' second album, "Dream Into Action", both of which ("Things Can Only Get
Better" and "Life in One Day") became worldwide hit singles; later that year, they went on tour as part of Jones' band.

 Other acts the group sang backup for include Japan, Ian Gillan, Aztec Camera, Maxi Priest, Aswad, Sam Brown, and Julia Fordham.

 Besides "The Tube", Afrodiziak also appeared on "Top of the Pops", "The Old Grey Whistle Test", "Solid Gold", and "American Bandstand".

 They performed live at the Montreux Jazz Festival, Live Aid Japan, Red Nose Day of Charity, and the first Free Nelson Mandela Concert.
</item 8>

<item 9>
The Flowers of Romance (band)
The Flowers of Romance were an early punk band, formed in mid-1976 by Jo Faull and Sarah Hall.

 The band never played live or released any recordings, and, like London SS and Masters of the Backside, are more famed for the number of band members that
later became well known, including: Sid Vicious of the Sex Pistols, Keith Levene (an early member of The Clash and later of Public Image Ltd) and Palmolive and
Viv Albertine, who went on to play in The Slits.

 Despite never playing live, they were interviewed by a fanzine named "SKUM", in which Sid Vicious proclaimed "I'll just be the yob that I am now".
</item 9>

<item 10>
Carlos Santana
Carlos Santana    (born July 20, 1947) is a Mexican and American musician who first became famous in the late 1960s and early 1970s with his band, Santana,
which pioneered a fusion of rock and Latin American music.

 The band's sound featured his melodic, blues-based guitar lines set against Latin and African rhythms featuring percussion instruments such as timbales and
congas not generally heard in rock music.

 Santana continued to work in these forms over the following decades.

 He experienced a resurgence of popularity and critical acclaim in the late 1990s.

 In 2003 "Rolling Stone" magazine listed Santana at number 20 on their list of the 100 Greatest Guitarists of All Time.

 He has won 10 Grammy Awards and three Latin Grammy Awards.
</item 10>

<item 11>
The V.I.P.s (band)
The V.I.P.s were a British R&B musical ensemble formed in Carlisle, Cumberland, (North West England) in late 1963, out of an earlier outfit known as The
Ramrods, who had formed in Carlisle in 1960.

 After a change of personnel in April 1967, the band changed their name to "Art", and released the album "Supernatural Fairy Tales".

 They also participated to a psychedelic bizarre album called "Featuring The Human Host And The Heavy Metal Kids" by a collective known as Hapshash and the
Coloured Coat, formed by Guy Stevens and an influential British graphic design and avant-garde musical partnership between Michael English and Nigel Waymouth.

 The musicians involved in that project were Mike Harrison on keys and vocals, Luther Grosvenor on guitars, Greg Ridley on bass and Mike Kellie on drums, as
well as performances by Stevens, English and Waymouth.

 It was the first time that the term "heavy metal" was ever used in music, even though that album had nothing to do with heavy metal music, being closer to
psychedelic music.
</item 11>

<item 12>
The Cold Nose
The Cold Nose is the debut album by Department of Eagles.

 It has been reissued twice.

 It was originally released in the US as The Whitey On The Moon UK LP on Isota Records on October 21, 2003, and reissued in the UK as The Cold Nose on Melodic
Records on January 8, 2008.

 The American Dust October 7, 2008 US reissue contains four bonus tracks.

 The album is sample-heavy and multilayered.

 The second track, "Sailing By Night," contains a sample of the song "Meetings Along The Edge" from the Philip Glass and Ravi Shankar project "Passages", as
well as a sample from the Yellow Magic Orchestra track, Rydeen.

 The third track "Noam Chomsky Spring Break 2002" samples the Regina Spektor song "Prisoners".

 It also samples Astor Piazzolla's composition "Oblivion" in the opening and closing sequences.
</item 12>

<item 13>
Suicide (1977 album)
Suicide is the debut album from the American rock band Suicide.

 It was released in 1977 on Red Star Records and produced by Craig Leon and Marty Thau.

 The album was recorded in four days at Ultima Sound Studios in New York and featured Martin Rev's minimalist electronics and harsh, repetitive rhythms paired
with Alan Vega's rock and roll-inspired vocals and depictions of urban life.
</item 13>

<item 14>
Ex Pistols
The Ex Pistols were a scam act introduced in 1979 by one-time Sex Pistols producer Dave Goodman after his services were substituted for those of professional
producers.

 The Ex Pistols existed as a sound-alike band meant to mislead fans due to the similar music, name, and artwork, that led people to believe their songs were
actually new or lost Sex Pistols recordings.
</item 14>

<item 15>
Seven (Poco album)
Seven is the sixth studio album (seventh overall) by American country rock band Poco.

 It is the first album they made after leader Richie Furay left the band.

 The front cover was designed by Phil Hartman.
</item 15>

<item 16>
Steve Winwood
Stephen Lawrence "Steve" Winwood (born 12 May 1948) is an English musician whose genres include rock, blue-eyed soul, rhythm and blues, blues rock, pop rock,
and jazz.

 Though primarily a vocalist and keyboardist, Winwood also plays bass guitar, drums, acoustic and electric guitar, mandolin, violin, and other strings.
</item 16>

<item 17>
RPA &amp; The United Nations of Sound
RPA & The United Nations of Sound are a British alternative rock band formed by vocalist Richard Ashcroft, former lead singer of The Verve.

 Ashcroft announced the formation of the band (which is a pseudonym more than a real band) and presented the video of the first single, "Are You Ready?"

, on 18 January 2010 in an exclusive premiere on the "NME" website.

 "Are You Ready?"

 was released only in the UK on 1 April 2010 in a limited edition 12" vinyl.

 On 9 April 2010 the band released a fanclub-only track, "Third Eye (Colombus Circle)".

 In the first two weeks of June Ashcroft and his musicians completed a European tour (Ancona, Paris, Berlin, Cologne, Amsterdam, Manchester and London), then
they played in Tokyo and Osaka on 7–8 August 2010 during the Summer Sonic Festival 2010 and also in Melbourne and Sydney respectively on 30 July and 31 July.

 The band played in Australia also during the Splendour in the Grass Festival in late July.
</item 17>

<item 18>
Into the Mirror Live
Into The Mirror Live / Black Reflections is live promotional EP of the band Sanctuary recorded on May 12, 1990 at The Country Club in Reseda, California, during
their "Into the Mirror Black" tour.

 Approximately 1000 CD copies of this were made and less than 500 were ever distributed to radio stations and record stores.

 Because of contractual problems with Epic Records, the full version was never released for public consumption.

 Epic Records destroyed 500+ copies of this CD.

 Warrel Dane has stated on several occasions that he has the master tapes and copyrights of the full show and intended to have it finally released.

 To date that has not happened.

 This CD has been heavily pirated over the years as a 2-on-1 CD with the Satan's Host "Metal From Hell" album on the notorious Reborn Classics record label.
</item 18>

<item 19>
Information (Berlin album)
Information is the first album by Berlin, released in 1980 by Vinyl Records.

 It was recorded during the period when Terri Nunn had temporarily left the band to pursue an acting career and Virginia Macolino performed the lead vocals.

 Several songs were written by previous lead singer Toni Childs who went solo prior to the album's release.
</item 19>

<item 20>
The Idols with Sid Vicious
The Idols with Sid Vicious is a concert album of former Sex Pistols bassist Sid Vicious performing with The Idols; though recorded in September 1978, it wasn't
released until 1993.

 Steve Dior provided a recording of this performance to the New Rose record label.

 It was originally released by the Fan Club division of New Rose.

 It was also released in Japan by Teichiku Records, under license from New Rose.
</item 20>
=== END ITEM id=ea0fa545b324e6c5 ===

=== ITEM id=4a4e64fc7699de96 ===
Gold sentences and facts:
Sentence 0: Milium (vernacular name milletgrass) is a genus of Eurasian, North American, and North African plants in the grass family.
  Fact 0.0: Milium's vernacular name is milletgrass.
  Fact 0.1: Milium is a genus of plants in the grass family.
  Fact 0.2: Milium plants are Eurasian, North American, and North African.
Sentence 1: Eucommia is a genus of small trees now native to China, with a fossil record that shows a much wider distribution.
  Fact 1.0: Eucommia is a genus of small trees.
  Fact 1.1: Eucommia trees are now native to China.
  Fact 1.2: The fossil record of Eucommia shows a much wider distribution.
Sentence 2:  The single living species, "Eucommia ulmoides", is near threatened in the wild, but is widely cultivated in China for its bark, and is highly valued in herbology such as traditional Chinese medicine.
  Fact 2.0: Eucommia has a single living species, Eucommia ulmoides.
  Fact 2.1: Eucommia ulmoides is near threatened in the wild.
  Fact 2.2: Eucommia ulmoides is widely cultivated in China for its bark.
  Fact 2.3: Eucommia ulmoides is highly valued in herbology, such as traditional Chinese medicine.

Retrieved items:
<item 1>
Lepidozamia comprises two Australian rainforest cycads (2n=18). Orange Field, a Sri Lankan tea factory founded in 1950, makes about 500,000 kg of black tea
annually for Middle Eastern and CIS markets, sourcing from 750 smallholders. Lithocarpus has 334 accepted East/Southeast Asian species; three Java endemics
listed here are endangered, while L. glaber occurs in Japan, China and Taiwan. Oaks (Querc
</item 1>

<item 2>
Lamiaceae (mint family) includes aromatic culinary, medicinal, ornamental, seed, and tuber crops. Perilla comprises cross-fertile Asian herbs, notably Korean
perilla and red or green shiso; its perilla ketone can cause fatal pulmonary edema in grazing cattle and horses. Ocimum includes basil and holy basil. Other
described mints include California’s shortspike hedgenettle and mustang mint, and western North America’s medicinal nettleleaf giant hyss
</item 2>

<item 3>
Oak
An oak is a tree or shrub in the genus Quercus ( ; Latin "oak tree") of the beech family, Fagaceae.

 There are approximately 600 extant species of oaks.

 The common name "oak" also appears in the names of species in related genera, notably "Lithocarpus" (stone oaks), as well as in those of unrelated species such
as "Grevillea robusta" (silky oaks) and the Casuarinaceae (she-oaks).

 The genus "Quercus" is native to the Northern Hemisphere, and includes deciduous and evergreen species extending from cool temperate to tropical latitudes in
the Americas, Asia, Europe, and North Africa.

 North America contains the largest number of oak species, with approximately 90 occurring in the United States, while Mexico has 160 species of which 109 are
endemic.

 The second greatest center of oak diversity is China, which contains approximately 100 species.
</item 3>

<item 4>
Eryngium
Eryngium is a genus of flowering plants in the family Apiaceae.

 There are about 250 species.

 The genus has a cosmopolitan distribution, with the center of diversity in South America.

 Common names include eryngo and amethyst sea holly (though the genus is not related to the true hollies, "Ilex").
</item 4>

<item 5>
Myrsine
Myrsine is a genus of flowering plants in the family Primulaceae.

 It was formerly placed in the family Myrsinaceae before this was merged into the Primulaceae.

 It is found nearly worldwide, primarily in tropical and subtropical areas.

 It contains about 200 species, including several notable radiations, such as the matipo of New Zealand and the kōlea of Hawaiʻ i (the New Zealand "black
matipo", "Pittosporum tenuifolium", is not related to "Myrsine").

 In the United States, members of this genus are known as colicwood.

 Some species, especially "M. africana", are grown as ornamental shrubs.
</item 5>

<item 6>
Carlina
Carlina is a genus of flowering plants in the aster family, Asteraceae.

 It is distributed from Madeira and the Canary Islands across Europe and northern Africa to Siberia and northwestern China.
</item 6>

<item 7>
Phyteuma
Phyteuma is a genus of flowering plants in the family Campanulaceae, native to Europe and Morocco.
</item 7>

<item 8>
Bothriochloa ischaemum
Bothriochloa ischaemum is a species of perennial grass in the family Poaceae, found throughout much of the world.

 It is commonly known as yellow bluestem.

 Two varieties are recognized, of which "Bothriochloa ischaemum" var.

 "ischaemum" is native to Europe, Asia, and Africa and naturalized elsewhere, and var.

 "songarica" is native to Asia and naturalized elsewhere.

 Var.

 "songarica" is an invasive weed in Texas, where it is known as "King Ranch bluestem"; it has displaced native grasses in large areas of central and south
Texas.
</item 8>

<item 9>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 9>

<item 10>
Colocasia
Colocasia is a genus of flowering plants in the family Araceae, native to southeastern Asia and the Indian subcontinent.

 Some species are widely cultivated and naturalized in other tropical and subtropical regions.

 Common names include tarul, karkala ko ganu, elephant-ear, taro, cocoyam, dasheen, chembu, champadhumpa, shavige gadde, and eddoe.

 Elephant-ear and cocoyam are also used for some other large-leaved genera in the Araceae, notably "Xanthosoma" and "Caladium".

 The generic name is derived from the ancient Greek word "kolokasion", which in the Greek botanist Dioscorides (1st century AD) meant the edible roots of both
"Colocasia esculenta" and "Nelumbo nucifera".

 It is thought that the edible roots of "Colocasia esculenta" have been cultivated in Asia for more than ten thousand years.

 The species "Colocasia esculenta" is an invasive species in wetlands along the American Gulf coast, where it threatens to displace native wetland plants.
</item 10>

<item 11>
Wild boar
The wild boar ("Sus scrofa"), also known as the wild swine or Eurasian wild pig, is a suid native to much of Eurasia, North Africa, and the Greater Sunda
Islands.

 Human intervention has spread its distribution further, making the species one of the widest-ranging mammals in the world, as well as the most widely spread
suiform.

 Its wide range, high numbers, and adaptability mean that it is classed as least concern by the IUCN and it has become an invasive species in part of its
introduced range.

 The animal probably originated in Southeast Asia during the Early Pleistocene, and outcompeted other suid species as it spread throughout the Old World.
</item 11>

<item 12>
Ardisia
Ardisia (coralberry or marlberry) is a genus of flowering plants in the family Primulaceae.

 It was in the former Myrsinaceae family now recognised as the myrsine sub-family Myrsinoideae.

 They are distributed in the Americas, Asia, Australia, and the Pacific Islands, mainly in the tropics.

 There are 400 to 500 species.
</item 12>

<item 13>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 13>

<item 14>
Alopecurus
Alopecurus, or foxtail grass, is a common and widespread genus of plants in the grass family.

 It is common across temperate and subtropical parts of Eurasia, northern Africa, and the Americas, as well as naturalized in Australia and on various islands.
</item 14>

<item 15>
Lithocarpus glaber
Lithocarpus glaber, the Japanese oak, is a tree species in the genus "Lithocarpus" found in Japan, China and Taïwan.
</item 15>

<item 16>
Milium (plant)
Milium (vernacular name milletgrass) is a genus of Eurasian, North American, and North African plants in the grass family.
</item 16>

<item 17>
Eucommia
Eucommia is a genus of small trees now native to China, with a fossil record that shows a much wider distribution.

 The single living species, "Eucommia ulmoides", is near threatened in the wild, but is widely cultivated in China for its bark, and is highly valued in
herbology such as traditional Chinese medicine.
</item 17>

<item 18>
Lithocarpus
Lithocarpus is a genus in the beech family Fagaceae, differing from "Quercus" in the erect spikes of insect-pollinated male flowers and the short styles with
punctate stigmas on the female flowers.

 The World Checklist (see link below) accepts 334 species, though some other texts suggest as few as 100 species.

 About 100 Asian species of the genus were formerly treated in the genus "Pasania".

 All are native to east and southeast Asia.

 These Asian species do not have a well-known English vernacular name, though the generic term stone oak has been proposed.
</item 18>

<item 19>
Eucryphia: seven mostly evergreen South American/Australian trees; classified in Cunoniaceae. Bothriochloa ischaemum: widespread grass; var. songarica invasive
in Texas. Eriogonum buckwheats: genus diverse across North America; E. heracleoides inhabits western U.S.; E. diclinum forms low mats on serpentine soils; E.
crosbyae occurs in Oregon/Nevada.
</item 19>

<item 20>
Ocimum
Ocimum is a genus of aromatic annual and perennial herbs and shrubs in the family Lamiaceae, native to the tropical and warm temperate regions of all 6
inhabited continents, with the greatest number of species in Africa.

 Its best known species are the cooking herb Cooking basil, "O. basilicum" and the medicinal herb Tulsi (holy basil), "O. tenuiflorum".
</item 20>
=== END ITEM id=4a4e64fc7699de96 ===

=== ITEM id=d34591c434e45c80 ===
Gold sentences and facts:
Sentence 0: A board of directors is a recognized group of people who jointly oversee the activities of an organization , which can be either a for - profit business , nonprofit organization , or a government agency . Such a board 's powers , duties , and responsibilities are determined by government regulations ( including the jurisdiction 's corporations law ) and the organization 's own constitution and bylaws . These authorities may specify the number of members of the board , how they are to be chosen , and how often they are to meet .
  Fact 0.0: A board of directors is a recognized group of people.
  Fact 0.1: A board of directors jointly oversees the activities of an organization.
  Fact 0.2: An organization overseen by a board of directors can be a for-profit business, a nonprofit organization, or a government agency.
  Fact 0.3: A board's powers, duties, and responsibilities are determined by government regulations, including the jurisdiction's corporations law.
  Fact 0.4: A board's powers, duties, and responsibilities are determined by the organization's own constitution and bylaws.
  Fact 0.5: The authorities over a board may specify the number of members of the board.
  Fact 0.6: The authorities over a board may specify how board members are chosen.
  Fact 0.7: The authorities over a board may specify how often the board is to meet.

Retrieved items:
<item 1>
In membership organizations, members usually elect the president, who chairs the board unless bylaws specify otherwise. Directors may be insiders—connected to
the organization as employees, executives, major shareholders, or stakeholder representatives—or outsiders with no other organizational ties. Insiders bring
operational knowledge; outside directors contribute independent perspectives and oversight, though they may lack industry familiarity. An executive director is
an insider who is also an executive; non-executive, shadow/de facto, and nominee directors are other categories. Individuals serving on
</item 1>

<item 2>
A board of directors jointly oversees an organization, with its powers and responsibilities set by law and the organization’s constitution or bylaws. Boards
serve businesses, nonprofits, government agencies, and membership organizations; authority and accountability vary. Members may be elected, appointed, or ex
officio, and bylaws generally govern their terms and removal. In public companies, shareholders elect directors, who act as fiduciaries representing them and
form the corporation’s highest management authority.
</item 2>

<item 3>
Board of directors
crisis Sales Security Service Strategic Supply chain Systems administrator Talent Technology Organization ( show ) Architecture Behavior Communication Culture
Conflict Development Engineering Hierarchy Patterns Space Structure Trade ( show ) Business analysis Business ethics Business plan Business judgment rule
Consumer behaviour Business operations International business Business model International trade Business process Business statistics Business and economics
portal Typical duties of boards of directors include : governing the organization by establishing broad policies and setting out strategic objectives ;
selecting , appointing , supporting and reviewing the performance of the chief executive ( of which the titles vary from organization to organization ; the
chief executive may be titled chief executive officer , president or executive director ) ; terminating the chief executive ; ensuring the availability of
adequate financial resources ; approving annual budgets ; accounting to the stakeholders for the organization 's performance ; setting the salaries ,
compensation and benefits of senior management ; The legal responsibilities of boards and board members vary with the nature of the organization , and between
jurisdictions . For companies with publicly trading stock , these responsibilities are typically much more rigorous and complex than for those of other types .
Typically , the board chooses one of its members to be the chairman ( more usually now called the `` chair '' or `` chairperson '' ) , who holds whatever title
is specified in the bylaws or articles of association .
</item 3>

<item 4>
Board of directors
3 `` Conflict of duty and interest '' 6.6. 3.1 Transactions with the company 6.6. 3.2 Use of corporate property , opportunity , or information 6.6. 3.3
Competing with the company 6.6. 4 Common law duties of care and skill 6.6. 5 Remedies for breach of duty 6.6. 6 Current trends 6.7 United States 6.7. 1 Sarbanes
-- Oxley Act 6.7. 2 Size 6.7. 3 Committees 6.7. 4 Compensation 6.8 Criticism 7 See also 8 Notes 9 References 9.1 Citations 9.2 Sources 10 External links
Terminology ( edit ) Other names include board of directors and advisors , board of governors , board of managers , board of regents , board of trustees , or
board of visitors . It may also be called `` the executive board '' and is often simply referred to as `` the board '' . Roles ( edit ) Business administration
Management of a business Accounting ( show ) Management accounting Financial accounting Financial audit Business entities ( show ) Cooperative Corporation
</item 4>

<item 5>
Board of directors
There are numerous types of business entities available throughout the world such as a corporation , limited liability company , cooperative , business trust ,
partnership , private limited company , and public limited company . Much of what has been written about boards of directors relates to boards of directors of
business entities actively traded on public markets . More recently , however , material is becoming available for boards of private and closely held businesses
including family businesses . A board - only organization is one whose board is self - appointed , rather than being accountable to a base of members through
elections ; or in which the powers of the membership are extremely limited . Membership organizations ( edit ) In membership organizations , such as a society
made up of members of a certain profession or one advocating a certain cause , a board of directors may have the responsibility of running the organization in
between meetings of the membership , especially if the membership meets infrequently , such as only at an annual general meeting . The amount of powers and
authority delegated to the board depend on the bylaws and rules of the particular organization . Some organizations place matters exclusively in the board 's
control while in others , the general membership retains full power and the board can only make recommendations .
</item 5>

<item 6>
Board of directors
The changes have therefore been the subject of some criticism . United States ( edit ) Sarbanes -- Oxley Act ( edit ) The Sarbanes -- Oxley Act of 2002 has
introduced new standards of accountability on boards of U.S. companies or companies listed on U.S. stock exchanges . Under the Act , directors risk large fines
and prison sentences in the case of accounting crimes . Internal control is now the direct responsibility of directors . The vast majority of companies covered
by the Act have hired internal auditors to ensure that the company adheres to required standards of internal control . The internal auditors are required by law
to report directly to an audit board , consisting of directors more than half of whom are outside directors , one of whom is a `` financial expert . '' The law
requires companies listed on the major stock exchanges ( NYSE , NASDAQ ) to have a majority of independent directors -- directors who are not otherwise employed
by the firm or in a business relationship with it . Size ( edit ) According to the Corporate Library 's study , the average size of publicly traded company 's
board is 9.2 members , and most boards range from 3 to 31 members .
</item 6>

<item 7>
Board of directors
See also ( edit ) Alternate director Celebrity board director Chairman Chief executive officer Corporate governance Corporate title Gender representation on
corporate boards of directors Interlocking directorate Governing boards of colleges and universities in the United States Managing director Non-executive
director Parliamentary procedure in the corporate world President ( corporate title ) Supervisory board ( in German : `` Aufsichtsrat '' ) Trustee Vorstand ,
German for `` management board '' Notes ( edit ) Jump up ^ For example , in the United Kingdom , see section 303 of the Companies Act 1985 . Jump up ^ In the
United Kingdom it is 28 days ' notice , see sections 303 ( 2 ) and 379 of the Companies Act 1985 . Jump up ^ In the United Kingdom , see section 304 ( 1 ) of
the Companies Act 1985 . A private company can not use a written resolution under section 381A -- a meeting must be held . Jump up ^ In the United Kingdom , see
sections 303 ( 2 ) and ( 3 ) of the Companies Act 1985 .
</item 7>

<item 8>
Board of directors
Although in 2002 the New York Stock Exchange and the NASDAQ required that nominating committees consist of independent directors as a condition of listing ,
nomination committees have historically received input from management in their selections even when the CEO does not have a position on the board . Shareholder
nominations can only occur at the general meeting itself or through the prohibitively expensive process of mailing out ballots separately ; in May 2009 the SEC
proposed a new rule allowing shareholders meeting certain criteria to add nominees to the proxy statement . In practice for publicly traded companies , the
managers ( inside directors ) who are purportedly accountable to the board of directors have historically played a major role in selecting and nominating the
directors who are voted on by the shareholders , in which case more `` gray outsider directors '' ( independent directors with conflicts of interest ) are
nominated and elected . Directors may also leave office by resignation or death . In some legal systems , directors may also be removed by a resolution of the
remaining directors ( in some countries they may only do so `` with cause '' ; in others the power is unrestricted ) .
</item 8>

<item 9>
Board of directors
In this capacity they establish policies and make decisions on issues such as whether there is dividend and how much it is , stock options distributed to
employees , and the hiring / firing and compensation of upper management . Governance ( edit ) Theoretically , the control of a company is divided between two
bodies : the board of directors , and the shareholders in general meeting . In practice , the amount of power exercised by the board varies with the type of
company . In small private companies , the directors and the shareholders are normally the same people , and thus there is no real division of power . In large
public companies , the board tends to exercise more of a supervisory role , and individual responsibility and management tends to be delegated downward to
individual professional executives ( such as a finance director or a marketing director ) who deal with particular areas of the company 's affairs . Another
feature of boards of directors in large public companies is that the board tends to have more de facto power . Many shareholders grant proxies to the directors
to vote their shares at general meetings and accept all recommendations of the board rather than try to get involved in management , since each shareholder 's
power , as well as interest and information is so small .
</item 9>

<item 10>
Board of directors
Most organizations have adopted Robert 's Rules of Order as its guide to supplement its own rules . In this book , the rules for conducting board meetings may
be less formal if there is no more than about a dozen board members present . An example of the informality is that motions are not required if it 's clear what
is being discussed . Size ( edit ) Historically , nonprofit boards have not uncommonly had large boards with up to twenty - four members , but a modern trend is
to have smaller boards as small as six or seven people . Studies suggest that after seven people , each additional person reduces the effectiveness of group -
decision - making . Non-corporate boards ( edit ) The role and responsibilities of a board of directors vary depending on the nature and type of business entity
and the laws applying to the entity ( see types of business entity ) . For example , the nature of the business entity may be one that is traded on a public
market ( public company ) , not traded on a public market ( a private , limited or closely held company ) , owned by family members ( a family business ) , or
exempt from income taxes ( a non-profit , not for profit , or tax - exempt entity ) .
</item 10>

<item 11>
A board of directors governs an organization by setting broad policies and strategic objectives, appointing, supporting, reviewing, and potentially dismissing
the chief executive, approving budgets, securing financial resources, overseeing senior-management compensation, and reporting performance to stakeholders. In
corporations with dispersed ownership, boards often nominate directors, creating self-perpetuation; in non-stock organizations without voting members, the board
may be the supreme authority and select its own members. Legal duties vary by organization and jurisdiction. The board typically elects a
</item 11>

<item 12>
Board of directors
Process and structure ( edit ) The process for running a board , sometimes called the board process , includes the selection of board members , the setting of
clear board objectives , the dissemination of documents or board package to the board members , the collaborative creation of an agenda for the meeting , the
creation and follow - up of assigned action items , and the assessment of the board process through standardized assessments of board members , owners , and
CEOs . The science of this process has been slow to develop due to the secretive nature of the way most companies run their boards , however some
standardization is beginning to develop . Some who are pushing for this standardization in the USA are the National Association of Corporate Directors ,
McKinsey Consulting and The Board Group . Board meetings ( edit ) A board of directors conducts its meetings according to the rules and procedures contained in
its governing documents . These procedures may allow the board to conduct its business by conference call or other electronic means . They may also specify how
a quorum is to be determined . Most organizations have adopted Robert 's Rules of Order as its guide to supplement its own rules .
</item 12>

<item 13>
Board of directors
This ensures a distinction between management by the executive board and governance by the supervisory board and allows for clear lines of authority . The aim
is to prevent a conflict of interest and too much power being concentrated in the hands of one person . There is a strong parallel here with the structure of
government , which tends to separate the political cabinet from the management civil service . In the United States , the board of directors ( elected by the
shareholders ) is often equivalent to the supervisory board , while the executive board may often be known as the executive committee ( operating committee or
executive council ) , composed of the CEO and their direct reports ( other C - level officers , division / subsidiary heads ) . History ( edit ) The meeting
room of the Heren XVII ( nl ) , the Dutch East India Company 's board of directors , in the Oost - Indisch Huis ( Amsterdam ) . The Dutch East India Company (
VOC ) is often considered by many to be an early pioneering model of the modern corporation . In 1610 , the company established its administrative center ( the
VOC 's second headquarters ) in Batavia with a Governor - General in charge , as the company 's de facto chief executive .
</item 13>

<item 14>
Board of directors
The setup of a board of directors vary widely across organizations and may include provisions that are applicable to corporations , in which the `` shareholders
'' are the members of the organization . A difference may be that the membership elects the officers of the organization , such as the president and the
secretary , and the officers become members of the board in addition to the directors and retain those duties on the board . The directors may also be
classified as officers in this situation . There may also be ex-officio members of the board , or persons who are members due to another position that they hold
. These ex-officio members have all the same rights as the other board members . Members of the board may be removed before their term is complete . Details on
how they can be removed are usually provided in the bylaws . If the bylaws do not contain such details , the section on disciplinary procedures in Robert 's
Rules of Order may be used . Corporations ( edit ) In a publicly held company , directors are elected to represent and are legally obligated as fiduciaries to
represent owners of the company -- the shareholders / stockholders .
</item 14>

<item 15>
Board of directors
However , in membership organizations , the members elect the president of the organization and the president becomes the chair of the board , unless the bylaws
say otherwise . Directors ( edit ) The directors of an organization are the persons who are members of its board . Several specific terms categorize directors
by the presence or absence of their other relationships to the organization . Inside director ( edit ) An inside director is a director who is also an employee
, officer , chief executive , major shareholder , or someone similarly connected to the organization . Inside directors represent the interests of the entity 's
stakeholders , and often have special knowledge of its inner workings , its financial or market position , and so on .
</item 15>

<item 16>
Board of directors
In most common law countries , the powers of the board are vested in the board as a whole , and not in the individual directors . However , in instances an
individual director may still bind the company by his acts by virtue of his ostensible authority ( see also : the rule in Turquand 's Case ) . Duties ( edit )
Main articles : Directors ' duties and Fiduciary duties Because directors exercise control and management over the organization , but organizations are ( in
theory ) run for the benefit of the shareholders , the law imposes strict duties on directors in relation to the exercise of their duties . The duties imposed
on directors are fiduciary duties , similar to those that the law imposes on those in similar positions of trust : agents and trustees . The duties apply to
each director separately , while the powers apply to the board jointly . Also , the duties are owed to the company itself , and not to any other entity . This
does not mean that directors can never stand in a fiduciary relationship to the individual shareholders ; they may well have such a duty in certain
circumstances . `` Proper purpose '' ( edit ) Directors must exercise their powers for a proper purpose .
</item 16>

<item 17>
Board of directors
Board of directors - wikipedia Board of directors Jump to : navigation , search `` Board Room '' and `` Board of Trustees '' redirect here . For other uses ,
see Board Room ( disambiguation ) and Board of Trustees ( disambiguation ) . A meeting of a board of directors of the Leipzig -- Dresden Railway Company in 1852
A board of directors is a recognized group of people who jointly oversee the activities of an organization , which can be either a for - profit business ,
nonprofit organization , or a government agency . Such a board 's powers , duties , and responsibilities are determined by government regulations ( including
the jurisdiction 's corporations law ) and the organization 's own constitution and bylaws . These authorities may specify the number of members of the board ,
how they are to be chosen , and how often they are to meet . In an organization with voting members , the board is accountable to , and might be subordinate to
, the organization 's full membership , which usually vote for the members of the board . In a stock corporation , non-executive directors are voted for by the
shareholders and the board is the highest authority in the management of the corporation .
</item 17>

<item 18>
Board of directors
According to Investopedia , some analysts think the ideal size is seven . State law may specify a minimum number of directors , maximum number of directors ,
and qualifications for directors ( e.g. whether board members must be individuals or may be business entities ) . Committees ( edit ) While a board may have
several committees , two -- the compensation committee and audit committee -- are critical and must be made up of at least three independent directors and no
inside directors . Other common committees in boards are nominating and governance . Compensation ( edit ) Directors of Fortune 500 companies received median
pay of $234,000 in 2011 . Directorship is a part - time job . A recent National Association of Corporate Directors study found directors averaging just 4.3
hours a week on board work . Surveys indicate that about 20 % of nonprofit foundations pay their board members , and 2 % of American nonprofit organizations do
. 80 % of nonprofit organizations require board members to personally contribute to the organization , as BoardSource recommends . This percentage has increased
in recent years .
</item 18>

<item 19>
Board of directors
Some jurisdictions also permit the board of directors to appoint directors , either to fill a vacancy which arises on resignation or death , or as an addition
to the existing directors. ( needs citation ) In practice , it can be quite difficult to remove a director by a resolution in general meeting . In many legal
systems , the director has a right to receive special notice of any resolution to remove him or her ; the company must often supply a copy of the proposal to
the director , who is usually entitled to be heard by the meeting . The director may require the company to circulate any representations that he wishes to make
. Furthermore , the director 's contract of service will usually entitle him to compensation if he is removed , and may often include a generous `` golden
parachute '' which also acts as a deterrent to removal . A recent study examines how corporate shareholders voted in director elections in the United States .
It found that directors received fewer votes from shareholders when their companies performed poorly , had excess CEO compensation , or had poor shareholder
protection . Also , directors received fewer votes when they did not regularly attend board meetings or received negative recommendations from a proxy advisory
firm .
</item 19>

<item 20>
Board of directors
The board of directors appoints the chief executive officer of the corporation and sets out the overall strategic direction . In corporations with dispersed
ownership , the identification and nomination of directors ( that shareholders vote for or against ) are often done by the board itself , leading to a high
degree of self - perpetuation . In a non-stock corporation with no general voting membership , the board is the supreme governing body of the institution ; its
members are sometimes chosen by the board itself . Contents ( hide ) 1 Terminology 2 Roles 3 Directors 3.1 Inside director 3.2 Outside director 3.3 Terminology
4 Process and structure 4.1 Board meetings 4.2 Size 5 Non-corporate boards 5.1 Membership organizations 6 Corporations 6.1 Governance 6.2 Two - tier system 6.3
History 6.4 Election and removal 6.5 Exercise of powers 6.6 Duties 6.6. 1 `` Proper purpose '' 6.6. 2 `` Unfettered discretion '' 6.6. 3 `` Conflict of duty and
interest '' 6.6.
</item 20>
=== END ITEM id=d34591c434e45c80 ===
