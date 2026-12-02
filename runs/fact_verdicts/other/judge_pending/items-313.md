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

=== ITEM id=fafd74b4169691a5 ===
Gold sentences and facts:
Sentence 0: The Segugio Italiano ] is an Italian breed of dog of the scenthound family.
  Fact 0.0: The Segugio Italiano is an Italian breed of dog.
  Fact 0.1: The Segugio Italiano belongs to the scenthound family.
Sentence 1: The Sapsali (삽살이) is a shaggy Korean breed of dog.
  Fact 1.0: The Sapsali is a shaggy Korean breed of dog.
  Fact 1.1: The Sapsali's Korean name is 삽살이.
Sentence 2:  Traditionally, these dogs were believed to dispel ghosts and evil spirits.
  Fact 2.0: Traditionally, Sapsali dogs were believed to dispel ghosts.
  Fact 2.1: Traditionally, Sapsali dogs were believed to dispel evil spirits.

Retrieved items:
<item 1>
Santa's Little Helper
Santa's Little Helper is a recurring character in the American animated television series "The Simpsons".

 He is the pet greyhound of the Simpson family.

 The dog was introduced in the first episode of the show, the 1989 Christmas special "Simpsons Roasting on an Open Fire", in which his owner abandons him for
finishing last in a greyhound race.

 Homer Simpson and his son Bart, who are at the race track in hope of winning some money for Christmas presents, see this and decide to adopt the dog.
</item 1>

<item 2>
The Bulldog is a muscular, wrinkled English breed, ranked fourth among US purebreds in 2007. West Siberian Laikas are versatile barking hunting dogs whose
formal breeding resumed in 1946. Mediterranean warren hounds, including Cretan and Canary Island hounds, typically hunt using smell, sight, and hearing. Segugio
Italiano has short- and wire-haired varieties. Guatemala’s national Dogo is locally recognized; Cuba’s Bull Mastiff-type Dog
</item 2>

<item 3>
Entlebucher Mountain Dog
The Entlebucher Sennenhund or Entlebucher Mountain Dog is a medium-sized herding dog, it is the smallest of the four Sennenhunds, a dog type that includes four
regional breeds.

 The name Sennenhund refers to people called "Senn", herders in the Swiss Alps.

 Entlebuch is a region in the canton of Lucerne in Switzerland.

 The breed is also known in English as the Entelbuch Mountain Dog, Entelbucher Cattle Dog, and similar combinations.
</item 3>

<item 4>
Shisa
Shisa (シーサー , Shīsā , Okinawan: "shiisaa") is a traditional Ryukyuan cultural artifact and decoration, often seen in similar pairs, resembling a cross between a
lion and a dog, from Okinawan mythology.

 In magic typology, they are sometimes also be classified as gargoyle beasts.

 Shisa are wards, believed to protect from some evils.

 People place pairs of shisa on their rooftops or flanking the gates to their houses, with the left shisa traditionally has a closed mouth, the right one an
open mouth.

 The open mouth traditionally wards off evil spirits, and the closed mouth keeps good spirits in.
</item 4>

<item 5>
Guatemalan Dogo
Guatemalan Dogo ("Dogo Guatemalteco"), formerly known as the Guatemalan Bull Terrier ("Bullterrier Guatemalteco"), and Guatemalan Mastiff, is a Molosser-type
dog breed originating in Guatemala.

 It is neither recognized by the Fédération Cynologique Internationale (FCI) nor the American Kennel Club (AKC).

 However, it has the official national recognition of the Asociación Canofila Guatemalteca (ACANGUA) where it belongs to the Group 2.2.1 - Mastiffs.

 As the unique breed originating in Guatemala, it is also the national dog of the country.

 Nowadays it has spread to various other countries, such as the USA.
</item 5>

<item 6>
Dogo Argentino
The Dogo Argentino, also known as the Argentine Mastiff, is a large, white, muscular dog that was developed in Argentina primarily for the purpose of big-game
hunting, including wild boar; the breeder, Antonio Nores Martínez, also wanted a dog that would exhibit steadfast bravery and willingly protect its human
companion.

 It was first bred in 1928, from the Cordoba Fighting Dog along with a wide array of other breeds including the Great Dane.
</item 6>

<item 7>
American Eskimo Dog
The American Eskimo Dog is a breed of companion dog originating in Germany.

 The American Eskimo is a member of the Spitz family.

 The breed's progenitors were German Spitz, but due to anti-German prejudice during the First World War, it was renamed "American Eskimo Dog".

 Although modern American Eskimos have been exported as German Spitz Gross (or Mittel, depending on the dog's height), the breeds have diverged and the
standards are significantly different.

 In addition to serving as a watchdog and companion, the American Eskimo Dog also achieved a high degree of popularity in the United States in the 1930s and
1940s as a circus performer.
</item 7>

<item 8>
Sapsali
The Sapsali (삽살이) is a shaggy Korean breed of dog.

 The word is followed in Korean by either "gae" (meaning "dog") or the suffix "ee"/"i", but is most commonly romanized as "Sapsaree".

 Traditionally, these dogs were believed to dispel ghosts and evil spirits.
</item 8>

<item 9>
German Spitz
German Spitz is used to refer to both a breed of dog and category or type of dog.

 Several modern breeds have been developed from the German Spitz, and are either registered as separate breeds or as varieties of German Spitz.

 All the "German Spitz type" dogs are dogs of the Spitz type of German origin.

 The Großspitz, Mittelspitz, and Kleinspitz breeds of "German Spitz type" are also called the German Spitz in English.
</item 9>

<item 10>
Bulldog
The Bulldog is a medium-sized breed of dog commonly referred to as the English Bulldog or British Bulldog.

 Other scent-hound breeds include the Small Greek Domestic Dog, Irish Wolfhound, Bluetick Coonhound, Finnish Lapphund, and the Basset Hound.

 The Bulldog is a muscular, hefty dog with a wrinkled face and a distinctive pushed-in nose.

 The American Kennel Club (AKC), The Kennel Club (UK), and the United Kennel Club (UKC) oversee breeding records.

 Bulldogs were the fourth most popular purebreed in the US in 2007 according to the American Kennel Club.
</item 10>

<item 11>
Appenzeller Sennenhund
The Appenzeller Sennenhund is a medium-size breed of dog, one of the four regional breeds of Sennenhund-type dogs from the Swiss Alps.

 The name Sennenhund refers to people called "Senn", herders in the Appenzell region of Switzerland.
</item 11>

<item 12>
Bernese Mountain Dog
The Bernese Mountain Dog (German: "Berner Sennenhund" ) is a large-sized breed of dog, one of the four breeds of Sennenhund-type dogs from the Swiss Alps.

 The name "Sennenhund" is derived from the German "Senne" ("alpine pasture") and "Hund" ("dog"), as they accompanied the alpine herders and dairymen called
"Senn".

 "Berner" (or "Bernese" in English) refers to the area of the breed’s origin, in the canton of Bern.

 This mountain dog was originally kept as a general farm dog.

 Large Sennenhunde in the past were also used as draft animals, pulling carts.

 The breed was officially established in 1907.

 In 1937, the American Kennel Club recognized it; today, the club classifies it as a member of the Working Group.
</item 12>

<item 13>
Chiribaya Dog
The Chiribaya Dog (Spanish: "perro Chiribaya" ) or Peruvian shepherd dog ("perro pastor Peruano ") was a pre-Columbian breed of dog from the southwest of Peru,
identified by the 42 mummies discovered by anthropologist Sonia Guillén Oneglio in the Ilo District, Moquegua Region, on the south coast of Peru.

 It has been established that it was a llama herding dog.

 The dogs were not only an important part of the social structure of the ancient Peruvians, but they received special treatment after death as well.

 The dog variety has been referred to in various Spanish-language documentaries under different terms, such as "el perro pastor Chribaya" ('the Chiribaya
shepherd dog') and "pastor Peruano " ('Peruvian shepherd'), though the ancient Peruvians did not keep sheep.

 Its original name is unknown.
</item 13>

<item 14>
American Eskimo: German Spitz-derived companion/watchdog, renamed amid WWI prejudice; popular U.S. circus performer. English Springer: affectionate gun dog for
flushing/retrieving, also sniffer; recognized 1902, with show/working lines. German Spitz Klein: small German Spitz-type toy/utility dog. Picardy Spaniel: older
French hunting spaniel, weatherproof; now less popular, prone to ear infections. Welsh Springer: red-and-white hunting dog, loyal
</item 14>

<item 15>
Greater Swiss Mountain Dog
The Greater Swiss Mountain Dog (German: "Grosser Schweizer Sennenhund" or French: "Grand Bouvier Suisse" ) is a dog breed which was developed in the Swiss Alps.

 The name "Sennenhund" refers to people called "Senn" or "Senner", dairymen and herders in the Swiss Alps.

 Greater Swiss Mountain Dogs are almost certainly the result of indigenous dogs mating with large mastiff types brought to Switzerland by foreign settlers.

 At one time, the breed was believed to have been among the most popular in Switzerland.

 It was assumed to have almost died out by the late 19th century, since its work was being done by other breeds or machines, but was rediscovered in the early
1900s.
</item 15>

<item 16>
Romanian Raven Shepherd Dog
The Romanian Raven Shepherd Dog is a very large Romanian livestock guardian dog, taxonomized within the second group of dog breeds - Pinscher and Schanuzer -
Molossoid Breeds - Swiss Mountain and Cattle Dogs, section 2.2: Molossoid Breeds - Mountain type.
</item 16>

<item 17>
Appenzeller cheese is Swiss hard cow’s-milk cheese cured with herbal brine. Swiss Sennenhunde are four tricolored Alpine farm-dog breeds; the Greater Swiss was
revived in the early 1900s, while the Entlebucher is smallest, Bernese served as farm and draft dog, and Appenzeller is medium-sized. Switzerland’s Appenzell
also produced two chicken varieties. Australia has about 123 million hectares of native forest. Canine degenerative my
</item 17>

<item 18>
Swiss mountain dog
Sennenhund, called Swiss mountain dogs or Swiss cattle dogs in English, are a type of dog originating in the Swiss Alps.

 The Sennenhund are farm dogs of the general molosser type.

 There are four breeds of Sennenhund, all sporting a unique tricolor coat.

 While the two larger ones share a heavy build and a calm temperament, the two smaller ones are more agile.

 The breeds range from medium in size to very large.

 The name Sennenhund refers to people called "Senn" or Senner, Swiss alpine herdsmen and dairymen, and does not translate as "mountain" or "cattle".
</item 18>

<item 19>
Segugio Italiano
The Segugio Italiano ] is an Italian breed of dog of the scenthound family.

 It comes in both short-haired and wire-haired varieties.

 It is thought to be an ancient breed, descended in pre-Roman eras from progenitor scenthounds in ancient Egypt.

 In 2009 ENCI (the Italian Kennel Club) registered 4,500 specimens of the short-haired variety and 1,740 wire-haired specimens, making this one of the top ten
breeds in Italy.
</item 19>

<item 20>
Dogo Cubano
Dogo Cubano also known as the Cuban Mastiff, Cuban Dogo and Cuban Dogge is an extinct dog breed from Cuba.

 It was of the Bull Mastiff type and was used for dog fighting.
</item 20>
=== END ITEM id=fafd74b4169691a5 ===

=== ITEM id=40cd8c8efceb9b25 ===
Gold sentences and facts:
Sentence 0:  He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.
  Fact 0.0: The writer has written three novels.
  Fact 0.1: The writer has written three collections of short stories.
  Fact 0.2: The writer has written a collection of novellas.
  Fact 0.3: The writer has written seven volumes of essays.
  Fact 0.4: Three of the writer's essay volumes have won National Book Critics Circle Award prizes.
  Fact 0.5: One of the writer's essay volumes, 'A Temple of Texts' (2006), won the Truman Capote Award for Literary Criticism.
Sentence 1: Naguib Mahfouz (Arabic: نجيب محفوظ‎ ‎ "Nagīb Maḥfūẓ ", ] ; December 11, 1911 – August 30, 2006) was an Egyptian writer who won the 1988 Nobel Prize for Literature.
  Fact 1.0: Naguib Mahfouz was born on December 11, 1911.
  Fact 1.1: Naguib Mahfouz died on August 30, 2006.
  Fact 1.2: Naguib Mahfouz's Arabic name is نجيب محفوظ, transliterated Nagīb Maḥfūẓ.
  Fact 1.3: Naguib Mahfouz was an Egyptian writer.
  Fact 1.4: Naguib Mahfouz won the 1988 Nobel Prize for Literature.

Retrieved items:
<item 1>
Thebes at War
Thebes at War is an early novel by the Egyptian writer Naguib Mahfouz.

 It was originally published in Arabic in 1944.

 An English translation by Humphrey Davies appeared in 2003.

 The novel is one of several that Mahfouz wrote at the beginning of his career, with Pharaonic Egypt as their setting.

 Others in this series of novels include "Khufu's Wisdom" (1939) and "Rhadopis of Nubia" (1943).

 All have been translated into English and appeared in one volume under the title "Three Novels of Ancient Egypt" (Everyman's Library, 2007).
</item 1>

<item 2>
Frances Liardet
Frances E. Liardet is a writer and translator of Arabic literature.

 She studied Creative Writing at the University of East Anglia.

 She has translated several book-length works, including two books by the modernist Egyptian writer Edwar al-Kharrat and one by Nobel Prize winner Naguib
Mahfouz.
</item 2>

<item 3>
Arabian Nights and Days
Arabian Nights and Days (1979) is a novel by Egyptian writer Naguib Mahfouz, winner of the Nobel Prize for Literature.

 The novel serves as a sequel and companion piece for "One Thousand and One Nights" and includes many of the same characters that appeared in the original work
such as Shahryar, Scheherazade, and Aladdin.
</item 3>

<item 4>
Cairo Trilogy
The Cairo Trilogy (Arabic: الثلاثية‎ ‎ ("The Trilogy") or ثلاثية القاهرة ("The Cairo Trilogy")) is a trilogy of novels written by the Egyptian novelist and
Nobel Prize winner Naguib Mahfouz, and one of the prime works of his literary career.
</item 4>

<item 5>
Nobel Prize in Literature
Since 1901, the Nobel Prize in Literature (Swedish: "Nobelpriset i litteratur" ) has been awarded annually to an author from any country who has, in the words
of the will of Alfred Nobel, produced "in the field of literature the most outstanding work in an ideal direction" (original Swedish: "den som inom litteraturen
har producerat det mest framstående verket i en idealisk riktning").

 Though individual works are sometimes cited as being particularly noteworthy, here "work" refers to an author's work as a whole.

 The Swedish Academy decides who, if anyone, will receive the prize in any given year.

 The academy announces the name of the chosen laureate in early October.

 It is one of the five Nobel Prizes established by the will of Alfred Nobel in 1895; the others are the Nobel Prize in Chemistry, Nobel Prize in Physics, Nobel
Peace Prize, and Nobel Prize in Physiology or Medicine.
</item 5>

<item 6>
Albert Camus
Albert Camus (] ; 7 November 1913 – 4 January 1960) was a French philosopher, author, and journalist.

 His views contributed to the rise of the philosophy known as absurdism.

 He wrote in his essay "The Rebel" that his whole life was devoted to opposing the philosophy of nihilism while still delving deeply into individual freedom.

 He won the Nobel Prize in Literature in 1957.
</item 6>

<item 7>
Billy Kahora
Billy Kahora is a Kenyan writer and editor based in Nairobi.

 He was commended by the 2007 Caine Prize judges for his story "Treadmill Love".

 His stories "Urban Zoning" and "Gorilla’s Apprentice" were shortlisted for the prize in 2012 and 2014, respectively.

 He has written the non-fiction novella "The True Story of David Munyakei" the screenplay for "Soul Boy" and co-wrote "Nairobi Half Life".

 As Managing Editor of Kwani Trust, Kahora has edited seven issues of the "Kwani?

" journal.

 He is a contributing editor to the "Chimurenga Chronic".
</item 7>

<item 8>
Naguib Mahfouz Medal for Literature
The Naguib Mahfouz Medal for Literature is a literary award for Arabic literature.

 It is given to the best contemporary novel written in Arabic, but not available in English translation.

 The winning book is then translated into English, and published by American University in Cairo Press.

 It was first awarded in 1996 and is presented annually on December 11, the birthday of Nobel laureate Naguib Mahfouz, by the President of the American
University in Cairo.
</item 8>

<item 9>
Naguib Mahfouz
Naguib Mahfouz (Arabic: نجيب محفوظ‎ ‎ "Nagīb Maḥfūẓ ", ] ; December 11, 1911 – August 30, 2006) was an Egyptian writer who won the 1988 Nobel Prize for
Literature.

 He is regarded as one of the first contemporary writers of Arabic literature, along with Tawfiq el-Hakim, to explore themes of existentialism.

 He published 34 novels, over 350 short stories, dozens of movie scripts, and five plays over a 70-year career.

 Many of his works have been made into Egyptian and foreign films.
</item 9>

<item 10>
Odysseas Elytis
Odysseas Elytis (Greek: Οδυσσέας Ελύτης , ] , pen name of Odysseas Alepoudellis, Greek: Οδυσσέας Αλεπουδέλλης ; 2 November 1911 – 18 March 1996) was regarded as
a major exponent of romantic modernism in Greece and the world.

 In 1979 he was awarded the Nobel Prize in Literature.
</item 10>

<item 11>
Bidaya wa Nihaya
Bidaya wa Nihaya (Arabic: بداية و نهاية‎ ‎ , English: A Beginning and an End ) is a 1960 Egyptian film directed by Salah Abouseif and based on the novel by the
same name.

 It was the first film adapted from a novel written by Nobel Prize winner Naguib Mahfouz.
</item 11>

<item 12>
Vann Nath
Vann Nath (Khmer: វ៉ាន់ណាត ; 1946 – September 5, 2011) was a Cambodian painter, artist, writer, and human rights activist who was one of a diverse group of
writers from 22 countries to receive the prestigious Lillian Hellman/Hammett Award, which recognizes courage in the face of political persecution—which he faced
during the Khmer Rouge.

 He was the eighth Cambodian to win the award since 1995.
</item 12>

<item 13>
Graph query row:
person: Naguib Mahfouz
Nobel_Prize_entity: Nobel Prize in Literature
relationship: AWARDED
year: 1988
years: None
connected: True
</item 13>

<item 14>
W. Somerset Maugham
William Somerset Maugham CH ( ; 25 January 1874 – 16 December 1965), better known as W. Somerset Maugham, was a British playwright, novelist and short story
writer.

 He was among the most popular writers of his era and reputedly the highest-paid author during the 1930s.
</item 14>

<item 15>
Erving Goffman
Erving Goffman (11 June 1922 – 19 November 1982) was a Canadian-American sociologist and writer, considered by some "the most influential American sociologist
of the twentieth century".

 In 2007 he was listed by "The Times Higher Education Guide" as the sixth most-cited author in the humanities and social sciences, behind Anthony Giddens,
Pierre Bourdieu and Michel Foucault, and ahead of Jürgen Habermas.
</item 15>

<item 16>
Robert Calder (writer)
Robert Lorin Calder, a Canadian writer and professor, won the Governor General's Award for English-language non-fiction in 1989 for his "Willie: The Life of W.
Somerset Maugham", a biography based on extensive archival work and interviews with surviving associates of Maugham, in particular Alan Searle.

 Unlike Ted Morgan, who had obtained permission from Maugham's executors to publish from Maugham's letters in his biography (1980), Calder was refused
permission to do so by the Royal Literary Fund and had to rely on paraphrase in referencing Maugham's unpublished correspondence.
</item 16>

<item 17>
William H. Gass
William Howard Gass (born July 30, 1924) is an American novelist, short-story writer, essayist, critic, and former philosophy professor.

 He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book
Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.

 His 1995 novel "The Tunnel" received the American Book Award.

 His 2013 novel "Middle C" won the 2015 William Dean Howells Medal.
</item 17>

<item 18>
François Englert
François Baron Englert (] ; born 6 November 1932) is a Belgian theoretical physicist and 2013 Nobel prize laureate (shared with Peter Higgs).

 He is Professor emeritus at the Université libre de Bruxelles (ULB) where he is member of the Service de Physique Théorique.

 He is also a Sackler Professor by Special Appointment in the School of Physics and Astronomy at Tel Aviv University and a member of the Institute for Quantum
Studies at Chapman University in California.

 He was awarded the 2010 J. J. Sakurai Prize for Theoretical Particle Physics (with Gerry Guralnik, C. R. Hagen, Tom Kibble, Peter Higgs, and Robert Brout), the
Wolf Prize in Physics in 2004 (with Brout and Higgs) and the High Energy and Particle Prize of the European Physical Society (with Brout and Higgs) in 1997 for
the mechanism which unifies short and long range interactions by generating massive gauge vector bosons.

 He has made contributions in statistical physics, quantum field theory, cosmology, string theory and supergravity.
</item 18>

<item 19>
The Beginning and the End (novel)
The Beginning and the End (بداية ونهاية) is a novel by Naguib Mahfouz, who was awarded the Nobel Prize in literature in 1988.

 An Egyptian, Naguib has been credited with modernizing Arabic literature, with his prolific writing style and his themes on existentialism.

 The novel is marked by very bold characterization by Naguib Mahfouz, for the time period that the story is set in.

 The story moves at a prolific pace and tries to look at the world from each characters view point.
</item 19>

<item 20>
Salah Abu Seif
Salah Abu Seif (Arabic: صلاح أبو سيف‎ ‎ , Ṣalāḥ Abū Sayf ) (May 10, 1915 – June 23, 1996) was one of the most famous Egyptian film directors, and is considered
to be the godfather of Neorealist cinema in Egypt.

 Many of the 41 films he directed are considered Egyptian classics.

 His film "Bidaya wa nihaya" (1960) was the first adaptation a novel by Nobel Prize winner Naguib Mahfouz.
</item 20>
=== END ITEM id=40cd8c8efceb9b25 ===

=== ITEM id=80eb9f5f92e9d534 ===
Gold sentences and facts:
Sentence 0: Year Film Nominees 2001 ( 74th ) Shrek Aron Warner Jimmy Neutron : Boy Genius Steve Oedekerk and John A. Davis Monsters , Inc . Pete Docter and John Lasseter 2002 ( 75th ) Spirited Away Hayao Miyazaki Ice Age Chris Wedge Lilo & Stitch Chris Sanders Spirit : Stallion of the Cimarron Jeffrey Katzenberg Treasure Planet Ron Clements 2003 ( 76th ) Finding Nemo Andrew Stanton Brother Bear Aaron Blaise and Robert Walker The Triplets of Belleville Sylvain Chomet ( 77th ) The Incredibles Brad Bird Shark Tale Bill Damaschke Shrek 2 Andrew Adamson 2005 ( 78th ) Wallace & Gromit : The Curse of the Were - Rabbit Nick Park and Steve Box Howl 's Moving Castle Hayao Miyazaki Corpse Bride Mike Johnson and Tim Burton 2006 ( 79th ) Happy Feet George Miller Cars John Lasseter Monster House Gil Kenan 2007 ( 80th ) Ratatouille Brad Bird Persepolis Marjane Satrapi and Vincent Paronnaud Surf 's Up Ash Brannon and Chris Buck 2008 ( 81st ) WALL - E Andrew Stanton Bolt Chris Williams and Byron Howard Kung Fu Panda John Stevenson and Mark Osborne 2009 ( 82nd ) Up Pete Docter Coraline Henry Selick Fantastic Mr. Fox Wes Anderson The Princess and the Frog John Musker and Ron Clements The Secret of Kells Tomm Moore
  Fact 0.0: At the 2001 (74th) list, Shrek was nominated with Aron Warner as nominee.
  Fact 0.1: At the 2001 (74th) list, Jimmy Neutron: Boy Genius was nominated with Steve Oedekerk and John A. Davis as nominees.
  Fact 0.2: At the 2001 (74th) list, Monsters, Inc. was nominated with Pete Docter and John Lasseter as nominees.
  Fact 0.3: At the 2002 (75th) list, Spirited Away was nominated with Hayao Miyazaki as nominee.
  Fact 0.4: At the 2002 (75th) list, Ice Age was nominated with Chris Wedge as nominee.
  Fact 0.5: At the 2002 (75th) list, Lilo & Stitch was nominated with Chris Sanders as nominee.
  Fact 0.6: At the 2002 (75th) list, Spirit: Stallion of the Cimarron was nominated with Jeffrey Katzenberg as nominee.
  Fact 0.7: At the 2002 (75th) list, Treasure Planet was nominated with Ron Clements as nominee.
  Fact 0.8: At the 2003 (76th) list, Finding Nemo was nominated with Andrew Stanton as nominee.
  Fact 0.9: At the 2003 (76th) list, Brother Bear was nominated with Aaron Blaise and Robert Walker as nominees.
  Fact 0.10: At the 2003 (76th) list, The Triplets of Belleville was nominated with Sylvain Chomet as nominee.
  Fact 0.11: At the (77th) list, The Incredibles was nominated with Brad Bird as nominee.
  Fact 0.12: At the (77th) list, Shark Tale was nominated with Bill Damaschke as nominee.
  Fact 0.13: At the (77th) list, Shrek 2 was nominated with Andrew Adamson as nominee.
  Fact 0.14: At the 2005 (78th) list, Wallace & Gromit: The Curse of the Were-Rabbit was nominated with Nick Park and Steve Box as nominees.
  Fact 0.15: At the 2005 (78th) list, Howl's Moving Castle was nominated with Hayao Miyazaki as nominee.
  Fact 0.16: At the 2005 (78th) list, Corpse Bride was nominated with Mike Johnson and Tim Burton as nominees.
  Fact 0.17: At the 2006 (79th) list, Happy Feet was nominated with George Miller as nominee.
  Fact 0.18: At the 2006 (79th) list, Cars was nominated with John Lasseter as nominee.
  Fact 0.19: At the 2006 (79th) list, Monster House was nominated with Gil Kenan as nominee.
  Fact 0.20: At the 2007 (80th) list, Ratatouille was nominated with Brad Bird as nominee.
  Fact 0.21: At the 2007 (80th) list, Persepolis was nominated with Marjane Satrapi and Vincent Paronnaud as nominees.
  Fact 0.22: At the 2007 (80th) list, Surf's Up was nominated with Ash Brannon and Chris Buck as nominees.
  Fact 0.23: At the 2008 (81st) list, WALL-E was nominated with Andrew Stanton as nominee.
  Fact 0.24: At the 2008 (81st) list, Bolt was nominated with Chris Williams and Byron Howard as nominees.
  Fact 0.25: At the 2008 (81st) list, Kung Fu Panda was nominated with John Stevenson and Mark Osborne as nominees.
  Fact 0.26: At the 2009 (82nd) list, Up was nominated with Pete Docter as nominee.
  Fact 0.27: At the 2009 (82nd) list, Coraline was nominated with Henry Selick as nominee.
  Fact 0.28: At the 2009 (82nd) list, Fantastic Mr. Fox was nominated with Wes Anderson as nominee.
  Fact 0.29: At the 2009 (82nd) list, The Princess and the Frog was nominated with John Musker and Ron Clements as nominees.
  Fact 0.30: At the 2009 (82nd) list, The Secret of Kells was nominated with Tomm Moore as nominee.

Retrieved items:
<item 1>
The Academy Award for Best Animated Feature recognizes animated films, with nominees’ credited directors and, under later rules, producers. The excerpt lists
winners from 2001–2016, including *Shrek*, *Spirited Away*, *Finding Nemo*, *Wallace & Gromit: The Curse of the Were-Rabbit*, *Ratatouille*, *Up*, *Frozen*, and
*Zootopia*. It also catalogs nominated films by studio and animation technique, highlighting Pixar,
</item 1>

<item 2>
Academy Award for Best Animated Feature
Band of Misfits , Shaun the Sheep Movie Nickelodeon Jimmy Neutron : Boy Genius , Rango Laika 0 5 Corpse Bride , Coraline , ParaNorman , The Boxtrolls , Kubo and
the Two Strings Les Armateurs The Triplets of Belleville , The Secret of Kells , Ernest & Celestine Fox Ice Age , Fantastic Mr. Fox , Ferdinand Cartoon Saloon
The Secret of Kells , Song of the Sea , The Breadwinner Sony Surf 's Up , The Pirates ! Band of Misfits Blue Sky Ice Age , Ferdinand Tim Burton Corpse Bride ,
Frankenweenie Computer - animated nominees ( edit ) Pixar ( edit ) Monsters , Inc .
</item 2>

<item 3>
Academy Award for Best Animated Feature
Fox Anomalisa My Life as a Zucchini Traditionally - animated nominees ( edit ) Disney ( edit ) Lilo & Stitch Treasure Planet Brother Bear The Princess and the
Frog Studio Ghibli ( edit ) Spirited Away Howl 's Moving Castle The Wind Rises The Tale of the Princess Kaguya When Marnie Was There The Red Turtle Les
Armateurs ( edit ) The Triplets of Belleville The Secret of Kells Ernest & Celestine Cartoon Saloon ( edit ) The Secret of Kells Song of the Sea The Breadwinner
Other films ( edit ) Spirit : Stallion of the Cimarron Persepolis The Illusionist Chico and Rita A Cat in Paris Boy and the World Loving Vincent Foreign
language films ( edit ) The Academy Awards have also nominated a number of non-English - language films .
</item 3>

<item 4>
Academy Award for Best Animated Feature
This could be the producer , the director , or both . For the 76th Academy Awards in 2004 , only the director ( s ) of the film received the nomination . For
the 86th Academy Awards ten years later , this was amended to include one producer and up to two directors . Winners and nominations ( edit ) 2000s ( edit )
Year Film Nominees 2001 ( 74th ) Shrek Aron Warner Jimmy Neutron : Boy Genius Steve Oedekerk and John A. Davis Monsters , Inc . Pete Docter and John Lasseter
2002 ( 75th ) Spirited Away Hayao Miyazaki Ice Age Chris Wedge Lilo & Stitch Chris Sanders Spirit : Stallion of the Cimarron Jeffrey Katzenberg Treasure Planet
Ron Clements 2003 ( 76th ) Finding Nemo Andrew Stanton Brother Bear Aaron Blaise and Robert Walker The Triplets of Belleville Sylvain Chomet ( 77th ) The
Incredibles Brad Bird Shark Tale Bill Damaschke Shrek 2 Andrew Adamson 2005 ( 78th ) Wallace & Gromit : The Curse of the Were -
</item 4>

<item 5>
Academy Award for Best Animated Feature
Ron Clements , and Osnat Shurer My Life as a Zucchini Claude Barras and Max Karli The Red Turtle Michaël Dudok de Wit and Toshio Suzuki 2017 ( 90th ) The Boss
Baby Tom McGrath and Ramsey Ann Naito The Breadwinner Nora Twomey and Anthony Leo Coco Lee Unkrich and Darla K. Anderson Ferdinand Carlos Saldanha Loving
Vincent Dorota Kobiela , Hugh Welchman , and Ivan Mactaggart Multiple wins ( edit ) 2 wins Brad Bird Pete Docter Andrew Stanton 1 win Chris Buck Byron Howard
Hayao Miyazaki Rich Moore Lee Unkrich Chris Williams Multiple nominations ( edit ) 3 nominations Ron Clements Pete Docter Hayao Miyazaki Chris Sanders 2
nominations Brad Bird Chris Buck Tim Burton Sylvain Chomet Dean DeBlois Byron Howard Travis Knight John Lasseter Rich Moore Tomm Moore John Musker Yoshiaki
Nishimura Andrew Stanton Toshio Suzuki Lee Unkrich Chris Williams Studio breakdown ( edit ) Studio Wins Nominations Films Pixar 8 11 Monsters , Inc.
</item 5>

<item 6>
The excerpt lists Best Animated Feature nominees and producers/directors for the 2013–2017 awards: winners include *Big Hero 6* (2014), *Inside Out* (2015),
*Zootopia* (2016), and *Coco* (2017). Pixar leads the studio tally with eight wins from 11 nominations. Brad Bird, Pete Docter, and Andrew Stanton have two wins
each; Ron Clements, Pete Docter, Hayao Miyaz
</item 6>

<item 7>
Academy Award for Best Animated Feature
( 82nd ) Up Pete Docter Coraline Henry Selick Fantastic Mr. Fox Wes Anderson The Princess and the Frog John Musker and Ron Clements The Secret of Kells Tomm
Moore 2010s ( edit ) Year Film Nominees ( 83rd ) Toy Story 3 Lee Unkrich How to Train Your Dragon Chris Sanders and Dean DeBlois The Illusionist Sylvain Chomet
2011 ( 84th ) Rango Gore Verbinski A Cat in Paris Alain Gagnol and Jean - Loup Felicioli Chico & Rita Fernando Trueba and Javier Mariscal Kung Fu Panda 2
Jennifer Yuh Nelson Puss in Boots Chris Miller 2012 ( 85th ) Brave Mark Andrews and Brenda Chapman Frankenweenie Tim Burton ParaNorman Sam Fell and Chris Butler
The Pirates ! Band of Misfits Peter Lord Wreck - It Ralph Rich Moore 2013 ( 86th ) Frozen Chris Buck , Jennifer Lee , and Peter Del Vecho The Croods Chris
Sanders , Kirk DeMicco , and Kristine Belson Despicable Me 2 Pierre Coffin , Chris Renaud ,
</item 7>

<item 8>
Academy Award for Best Animated Feature
The criticism of Best Animated Feature was particularly prominent at the 81st Academy Awards , in which WALL - E won the award but was not nominated for Best
Picture , despite receiving widespread acclaim from critics and audiences and being generally considered one of the best films of 2008 . This led to controversy
over whether the film was deliberately snubbed of the nomination by the Academy . Film critic Peter Travers commented that `` If there was ever a time where an
animated feature deserved to be nominated for Best Picture , it 's WALL - E . '' However , official Academy Award regulations state that any movie nominated for
this category can still be nominated for Best Picture . There have been complaints that the Best Animated Feature award is held in unfairly low regard by
Academy members with many members refusing to vote for films they consider mere children 's fare beneath them , or letting their own children see the films and
go with their opinions instead . The dominance of Disney and Pixar allegedly as a result of this bias is suggested to be injuring the credibility of the award .
</item 8>

<item 9>
Academy Award for Best Animated Feature
2005 ( 78th ) Wallace & Gromit : The Curse of the Were - Rabbit Nick Park and Steve Box Howl 's Moving Castle Hayao Miyazaki Corpse Bride Mike Johnson and Tim
Burton 2006 ( 79th ) Happy Feet George Miller Cars John Lasseter Monster House Gil Kenan 2007 ( 80th ) Ratatouille Brad Bird Persepolis Marjane Satrapi and
Vincent Paronnaud Surf 's Up Ash Brannon and Chris Buck 2008 ( 81st ) WALL - E Andrew Stanton Bolt Chris Williams and Byron Howard Kung Fu Panda John Stevenson
and Mark Osborne 2009 ( 82nd ) Up Pete Docter Coraline Henry Selick Fantastic Mr.
</item 9>

<item 10>
Academy Award for Best Animated Feature
Book Portal Academy Award for Best Animated Feature Shrek -- Aron Warner ( 2001 ) Spirited Away -- Hayao Miyazaki ( 2002 ) Finding Nemo -- Andrew Stanton ( 2003
) The Incredibles -- Brad Bird ( 2004 ) Wallace & Gromit : The Curse of the Were - Rabbit -- Nick Park and Steve Box ( 2005 ) Happy Feet -- George Miller ( 2006
) Ratatouille -- Brad Bird ( 2007 ) WALL - E -- Andrew Stanton ( 2008 ) Up -- Pete Docter ( 2009 ) Toy Story 3 -- Lee Unkrich ( 2010 ) Rango -- Gore Verbinski (
2011 ) Brave -- Mark Andrews and Brenda Chapman ( 2012 ) Frozen -- Chris Buck , Jennifer Lee , and Peter Del Vecho ( 2013 ) Big Hero 6 -- Don Hall , Chris
Williams , and Roy Conli ( 2014 ) Inside Out -- Pete Docter and Jonas Rivera ( 2015 ) Zootopia -- Byron Howard , Rich Moore , and Clark Spencer ( 2016 )
Retrieved from `` https://en.wikipedia.org/w/index.
</item 10>

<item 11>
Academy Award for Best Animated Feature
In 2009 , when the nominee slots for Best Picture were doubled to ten , Up was nominated for both Best Animated Feature and Best Picture at the 82nd Academy
Awards , the first film to do so since the creation of the Animated Feature category . This feat was repeated the following year by Toy Story 3 . Since 2010
onward , with the increasing competitiveness of the Animated Feature category , Pixar ( a perennial nominee ) did not receive nominations for several recent
films considering the studio has released films of more mixed critical reaction and box office earnings , while Pixar 's sister studio Disney Animation won
their first three awards . In 2010 , the Academy enacted a new rule regarding the performance capture technique employed in films such as Disney 's A Christmas
Carol from Robert Zemeckis and The Adventures of Tintin from Steven Spielberg , and how they might not be eligible in this category in the future . This rule
was possibly made to prevent nominations of live - action films that rely heavily on motion capture , such as James Cameron 's Avatar . When the category was
first instated , the nomination went to the person ( s ) most involved in creating the winning film .
</item 11>

<item 12>
Academy Award for Best Animated Feature
Finding Nemo The Incredibles Cars Ratatouille WALL - E Up Toy Story 3 Brave Inside Out Coco Disney ( edit ) Bolt Wreck - It Ralph Frozen Big Hero 6 Zootopia
Moana DreamWorks Animation ( edit ) Shrek Shrek 2 Shark Tale Kung Fu Panda How to Train Your Dragon Kung Fu Panda 2 Puss in Boots The Croods How to Train Your
Dragon 2 The Boss Baby Nickelodeon ( edit ) Jimmy Neutron : Boy Genius Rango Blue Sky ( edit ) Ice Age Ferdinand Other films ( edit ) Monster House Happy Feet
Surf 's Up Despicable Me 2 Stop - motion nominees ( edit ) Aardman ( edit ) Wallace & Gromit : The Curse of the Were - Rabbit The Pirates ! Band of Misfits
Shaun the Sheep Movie Laika ( edit ) Coraline ParaNorman The Boxtrolls Kubo and the Two Strings Tim Burton ( edit ) Corpse Bride Frankenweenie Other films (
edit ) Fantastic Mr.
</item 12>

<item 13>
Academy Award for Best Animated Feature
3 Les Armateurs 3.3. 4 Cartoon Saloon 3.3. 5 Other films 4 Foreign language films 5 Events 6 See also 7 External links History ( edit ) For much of the Academy
Awards ' history , AMPAS was resistant to the idea of a regular Oscar for animated features considering there were simply too few produced to justify such
consideration . Instead , the Academy occasionally bestowed special Oscars for exceptional productions , usually for Walt Disney Pictures , such as for Snow
White and the Seven Dwarfs in 1938 , and the Special Achievement Academy Award for the live action / animated hybrid Who Framed Roger Rabbit in 1989 and Toy
Story in 1996 . In fact , prior to the creation of the award , only one animated film received a Best Picture nomination : 1991 's Beauty and the Beast , also
by Walt Disney Pictures . By 2001 , the rise of sustained competitors to Disney in the feature animated film market , such as DreamWorks Animation ( ironically
, founded by former Disney executive Jeffrey Katzenberg ) , created an increase of film releases of significant annual number enough for AMPAS to reconsider .
</item 13>

<item 14>
Academy Award for Best Animated Feature
The Academy Award for Best Animated Feature was first given out at the 74th Academy Awards , held on March 24 , 2002 . The Academy included a rule that stated
that the award would not be presented in a year in which fewer than eight eligible films opened in theaters . People in the animation industry and fans
expressed hope that the prestige from this award and the resulting boost to the box office would encourage the increased production of animated features . Some
members and fans have criticized the award , however , saying it is only intended to prevent animated films from having a chance of winning Best Picture .
DreamWorks had advertised heavily during the holiday 2001 season for Shrek , but was disappointed when the rumored Best Picture nomination did not materialize ,
though it was nominated for and ended up winning the inaugural Best Animated Feature award. . the Shrek franchise to date is most succsfull franchise with one
win and three nomtied .
</item 14>

<item 15>
The Academy Award for Best Animated Feature honors animated films by the Academy of Motion Picture Arts and Sciences. Eligible films must run over 40 minutes,
feature a significant number of animated major characters, and use animation for at least 75% of their running time. First awarded at the 2002 Oscars for films
released in 2001, it initially required at least eight eligible theatrical releases that year. Shrek won the inaugural award. Some critics argue the category
limits animated films’ chances of winning
</item 15>

<item 16>
Academy Award for Best Animated Feature
Spirited Away ( Japanese ) The Triplets of Belleville ( French ) Howl 's Moving Castle ( Japanese ) Persepolis ( French ) The Illusionist ( French ) Chico and
Rita ( Spanish ) A Cat in Paris ( French ) Ernest & Celestine ( French ) The Wind Rises ( Japanese ) The Tale of the Princess Kaguya ( Japanese ) Boy and the
World ( Portuguese ) When Marnie Was There ( Japanese ) My Life as a Zucchini ( French ) All the Japanese films on this list have also been released with
English - language dubbing . Events ( edit ) Jump up ^ ( 1 ) Jump up ^ `` ' Shrek ' wins for animated feature '' . USA Today . Associated Press . March 25 ,
2002 . Retrieved March 29 , 2012 . Jump up ^ `` 100 Greatest Movies , TV Shows , and More '' . Entertainment Weekly . December 4 , 2009 . Retrieved March 29 ,
2012 . ^ Jump up to : `` Rule Seven : Special Rules for the Animated Feature Film Award '' .
</item 16>

<item 17>
Academy Award for Best Animated Feature
The Academy Award for Best Animated Feature was first awarded in 2002 for films made in 2001 . The entire AMPAS membership has been eligible to choose the
winner since the award 's inception . If there are sixteen or more films submitted for the category , the winner is voted from a shortlist of five films , which
has happened eight times , otherwise there will only be three films on the shortlist . Additionally , eight eligible animated features must have been
theatrically released in Los Angeles County within the calendar year for this category to be activated . Animated films can be nominated for other categories ,
but have rarely been so ; Beauty and the Beast ( 1991 ) was the first animated film ever nominated for Best Picture . Up ( 2009 ) and Toy Story 3 ( 2010 ) also
received Best Picture nominations after the Academy expanded the number of nominees from five to ten . Waltz with Bashir ( 2008 ) is the only animated film ever
nominated for Best Foreign Language Film ( though it did not receive a nomination for Best Animated Feature ) .
</item 17>

<item 18>
The Best Animated Feature Oscar began in 2002 for films released in 2001, after animation’s growing output made a regular award viable. Eligibility requires at
least eight qualifying theatrical releases in Los Angeles County; the shortlist has three films, or five when at least 16 are submitted. All Academy members may
vote. Animated films have occasionally earned nominations elsewhere: Beauty and the Beast, Up, and Toy Story 3 for Best Picture; Waltz with Bashir for Foreign
Language Film;
</item 18>

<item 19>
Academy Award for Best Animated Feature
Retrieved January 23 , 2018 . See also ( edit ) Lists of animated feature films BAFTA Award for Best Animated Film Annie Award for Best Animated Feature Academy
Award for Best Animated Short Film Golden Globe Award for Best Animated Feature Film Critics ' Choice Movie Award for Best Animated Feature Annie Award for Best
Animated Feature -- Independent List of animated feature films nominated for Academy Awards Producers Guild of America Award for Best Animated Motion Picture
Saturn Award for Best Animated Film External links ( edit ) Academy Awards Database -- AMPAS Academy Award WInning Feature Films at BCDB Best Animated Picture
Submissions for 2011 Oscars Academy Awards Academy of Motion Picture Arts and Sciences ( AMPAS ) Records Most wins per ceremony Oscar season Governors Awards
Nicholl Fellowships in Screenwriting Pre-show Awards of Merit Best Picture Director Actor Actress Supporting Actor Supporting Actress Adapted Screenplay
Original Screenplay Animated Feature Documentary Feature Foreign Language Film Animated Short Film Documentary Short Subject Live Action Short Film
Cinematography Costume Design Film Editing Makeup and Hairstyling Original Score Original Song Production Design Sound Editing Sound Mixing Visual Effects
Special awards Governors Awards Academy Honorary Award Irving G.
</item 19>

<item 20>
Academy Award for Best Animated Feature
Academy award for Best animated Feature - wikipedia Academy award for Best animated Feature Jump to : navigation , search Academy Award for Best Animated
Feature Awarded for The best animated film with a running time of more than 40 minutes , a significant number of the major characters animated , and at least 75
percent of the picture 's running time including animation . Country United States Presented by Academy of Motion Picture Arts and Sciences ( AMPAS ) First
awarded 2001 ( for Shrek ) Currently held by Zootopia ( 2016 ) Website oscars.org The Academy Awards are given each year by the Academy of Motion Picture Arts
and Sciences ( AMPAS or the Academy ) for the best films and achievements of the previous year . The Academy Award for Best Animated Feature is given each year
for animated films . An animated feature is defined by the Academy as a film with a running time of more than 40 minutes in which characters ' performances are
created using a frame - by - frame technique , a significant number of the major characters are animated , and animation figures in no less than 75 percent of
the running time .
</item 20>
=== END ITEM id=80eb9f5f92e9d534 ===

=== ITEM id=822c0fa707951e5f ===
Gold sentences and facts:
Sentence 0: The village of New Earswick was built as a genuine mixed community . There was housing for both workers and managers , in a green setting with gardens for each home with its own 2 fruit trees . It was founded by the York philanthropist , Joseph Rowntree , who was quoted as saying , `` I do not want to establish communities bearing the stamp of charity but rather of rightly ordered and self governing communities '' . The first 28 houses were built between 1902 and 1904 by the architect Raymond Unwin , after which the Joseph Rowntree Village Trust ( now the Joseph Rowntree Housing Trust ) was established to continue building and manage the new village . The Joseph Rowntree Housing Trust is part of the Joseph Rowntree Foundation .
  Fact 0.0: New Earswick was built as a genuine mixed community.
  Fact 0.1: New Earswick had housing for both workers and managers.
  Fact 0.2: New Earswick is set in a green setting.
  Fact 0.3: Each home in New Earswick had a garden.
  Fact 0.4: Each home in New Earswick had its own 2 fruit trees.
  Fact 0.5: New Earswick was founded by the York philanthropist Joseph Rowntree.
  Fact 0.6: Joseph Rowntree said he did not want to establish communities bearing the stamp of charity but rather of rightly ordered and self governing communities.
  Fact 0.7: The first 28 houses of New Earswick were built between 1902 and 1904.
  Fact 0.8: The architect Raymond Unwin built the first 28 houses of New Earswick.
  Fact 0.9: The Joseph Rowntree Village Trust, now the Joseph Rowntree Housing Trust, was established after the first houses were built to continue building and manage the new village.
  Fact 0.10: The Joseph Rowntree Housing Trust is part of the Joseph Rowntree Foundation.
Sentence 1: As a result of the report , Joseph Rowntree 's conviction that it must be possible to provide better housing for people on low incomes led him to acquire 150 acres of land near the village of Earswick , two and a half miles to the north of the centre of York . The planner Raymond Unwin and the architect Barry Parker were commissioned to produce an overall plan for a new ' garden ' village and the detailed designs for its first houses . They also designed the garden cities of Letchworth and Welwyn Garden City .
  Fact 1.0: Joseph Rowntree's conviction followed from a report.
  Fact 1.1: Joseph Rowntree was convinced it must be possible to provide better housing for people on low incomes.
  Fact 1.2: Joseph Rowntree acquired 150 acres of land near the village of Earswick.
  Fact 1.3: The land near Earswick is two and a half miles north of the centre of York.
  Fact 1.4: The planner Raymond Unwin and the architect Barry Parker were commissioned to produce an overall plan for a new 'garden' village.
  Fact 1.5: Raymond Unwin and Barry Parker were commissioned to produce the detailed designs for the first houses of the new garden village.
  Fact 1.6: Raymond Unwin and Barry Parker designed the garden cities of Letchworth and Welwyn Garden City.

Retrieved items:
<item 1>
New Earswick is a model village and civil parish north of York, by the River Foss, with 2,737 residents in 2011. Joseph Rowntree founded it to provide good,
affordable homes for working people; the first 28 houses were built in 1902–04 to plans by Raymond Unwin, with Barry Parker. Managed by the Joseph Rowntree
Housing Trust, it features gardens and protected green space. The village has schools, a community hall, shops
</item 1>

<item 2>
New Earswick
Retrieved 12 December 2010 . Jump up ^ `` Procol Harum and Pink Floyd play New Earswick '' . Archived from the original on 30 March 2014 . Jump up ^ `` Transdev
Bus Service '' . Retrieved 12 December 2010 . Jump up ^ `` First Bus Services '' . Retrieved 12 December 2010 . Jump up ^ Butt , R.V.J. ( 1995 ) . The Directory
of Railway Stations : details every public and private passenger station , halt , platform and stopping place , past and present ( 1st ed . ) . Sparkford :
Patrick Stephens Ltd . ISBN 978 - 1 - 85260 - 508 - 7 . OCLC 60251199 . Jump up ^ `` Primary School '' . Retrieved 12 December 2010 . Jump up ^ `` Catchment
Area '' ( PDF ) . Retrieved 12 December 2010 . Jump up ^ `` Cricket '' . Retrieved 16 March 2014 . Jump up ^ `` New Earswick All Blacks '' .
</item 2>

<item 3>
Winnie-the-Pooh
For example , the fictional `` Hundred Acre Wood '' was in reality Five Hundred Acre Wood ; Galleon 's Leap was inspired by the prominent hilltop of Gill 's Lap
, while a clump of trees just north of Gill 's Lap became Christopher Robin 's The Enchanted Place because no - one had ever been able to count whether there
were sixty - three or sixty - four trees in the circle . The landscapes depicted in E.H. Shepard 's illustrations for the Winnie - the - Pooh books were
directly inspired by the distinctive landscape of Ashdown Forest , with its high , open heathlands of heather , gorse , bracken and silver birch punctuated by
hilltop clumps of pine trees . Many of Shepard 's illustrations can be matched to actual views , allowing for a degree of artistic licence . Shepard 's sketches
of pine trees and other forest scenes are held at the Victoria and Albert Museum in London . The game of Poohsticks was originally played by Christopher Milne
on a footbridge across a tributary of the River Medway in Posingford Wood , close to Cotchford Farm .
</item 3>

<item 4>
New Earswick
The planner Raymond Unwin and the architect Barry Parker were commissioned to produce an overall plan for a new ' garden ' village and the detailed designs for
its first houses . They also designed the garden cities of Letchworth and Welwyn Garden City . The building of New Earswick created a balanced village community
where rents were kept low , but still represented a modest commercial return on the capital invested . Houses were open to any working people , not just
Rowntree employees . The village was to be a demonstration of good practice . The Trust Deed of the Joseph Rowntree Village Trust , which was set up in 1904 to
build and manage New Earswick , safeguarded generous open green space . All the grass verges were planted with trees after which almost all the roads are named
. The village was built with bricks that were made in the brickworks on the outskirts of New Earswick . From 1950 the brickyard , which closed down in the 1930s
, was developed into a nature reserve . Due to their religious beliefs , The Rowntree family decreed there would not be a public house in the village .
</item 4>

<item 5>
New Earswick
The Joseph Rowntree Housing Trust . Retrieved 4 March 2017 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=New_Earswick&oldid=826057861 ''
Categories : Model villages Villages and areas in the City of York Civil parishes in North Yorkshire Rowntree family Hidden categories : All articles with dead
external links Articles with dead external links from November 2017 Articles with permanently dead external links Use British English from October 2013 Use dmy
dates from October 2013 Articles with OS grid coordinates Coordinates on Wikidata All articles with unsourced statements Articles with unsourced statements from
April 2013 Talk Contents About Wikipedia Cebuano Gaeilge Nederlands Polski Svenska Edit links This page was last edited on 16 February 2018 , at 23 : 16 . Text
is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 5>

<item 6>
New Earswick, founded by Joseph Rowntree, is a planned village near York built to provide affordable homes. Reading FC, founded in 1871 and nicknamed the
Royals, has played at Madejski Stadium since 1998. The club won the Championship in 2006 and 2012, earning its first Premier League promotion in 2006; it set a
106-point second-tier record in 2005–06. Reading reached the 2017 Championship play-off final
</item 6>

<item 7>
New Earswick
There is a library based in the Integrated Children 's Centre at the local primary school , a doctor 's surgery and a range of shops , including two general
stores , a pet shop and Post Office . As of 2017 the Post Office is situated within the Folk Hall . The village has 36 allotments in two areas , Willow Bank and
Sleeper Path . In the 1960s , the Folk Hall was a live music venue featuring the likes of Procol Harum and Pink Floyd . Geography ( edit ) The River Foss runs
along the eastern boundary of New Earswick with the York to Scarborough Line running to the west . The Nestle factory and grounds mark the southern border with
the northern border being the A1237 York Outer Ring Road . The village was built using bricks from the brickworks on the outskirts of the village . From 1950
the brickyard was developed into a nature reserve . The reserve is the home of New Earswick Angling Club , which was formed in 1948 .
</item 7>

<item 8>
New Earswick
New Earswick - wikipedia New Earswick Jump to : navigation , search New Earswick New Earswick New Earswick shown within North Yorkshire Population 2,737 ( 2011
) OS grid reference SE609555 Civil parish New Earswick Unitary authority City of York Ceremonial county North Yorkshire Region Yorkshire and the Humber Country
England Sovereign state United Kingdom Post town YORK Postcode district YO32 Dialling code 01904 Police North Yorkshire Fire North Yorkshire Ambulance Yorkshire
EU Parliament Yorkshire and the Humber UK Parliament York Outer List of places UK England Yorkshire 53 ° 59 ′ 31 '' N 1 ° 04 ′ 21 '' W ﻿ / ﻿ 53.992020 ° N
1.072380 ° W ﻿ / 53.992020 ; - 1.072380 Coordinates : 53 ° 59 ′ 31 '' N 1 ° 04 ′ 21 '' W ﻿ / ﻿ 53.992020 ° N 1.072380 ° W ﻿ / 53.992020 ; - 1.
</item 8>

<item 9>
In 1924, Inspector Vyner questions Mary and Anna about Green’s murder. Edith’s family learns Marigold is her daughter; Edith inherits a publishing company,
takes Marigold from the Drewes, and leaves for London. Mrs Patmore plans to buy a cottage, and Bunting moves away while Tom stays. Police later question Baxter,
who voices suspicions about Bates. Anna and Bates reconcile after he explains he planned—but never went—to kill Green. Thomas seeks a “c
</item 9>

<item 10>
New Earswick
Jump up ^ `` New Earswick All Blacks '' . Archived from the original on 16 January 2008 . Jump up ^ Havard , Jane ( 1992 ) . A Bit On The Side . Menoshire . p.
1 . ISBN 0947981667 . External links ( edit ) `` New Earswick , York '' . The Joseph Rowntree Housing Trust . Retrieved 4 March 2017 .
</item 10>

<item 11>
Factory
Richard Arkwright is the person credited with inventing the prototype of the modern factory . After he patented his water frame in 1769 , he established
Cromford Mill , in Derbyshire , England , significantly expanding the village of Cromford to accommodate the migrant workers new to the area . The factory
system was a new way of organizing labour made necessary by the development of machines which were too large to house in a worker 's cottage . Working hours
were as long as they had been for the farmer , that is , from dawn to dusk , six days per week . Overall , this practice essentially reduced skilled and
unskilled workers to replaceable commodities . Arkwright 's factory was the first successful cotton spinning factory in the world ; it showed unequivocally the
way ahead for industry and was widely copied . Between 1820 and 1850 mechanized factories supplanted traditional artisan shops as the predominant form of
manufacturing institution , because the larger - scale factories enjoyed a significant technological advantage over the small artisan shops . The earliest
factories ( using the factory system ) developed in the cotton and wool textiles industry . Later generations of factories included mechanized shoe production
and manufacturing of machinery , including machine tools .
</item 11>

<item 12>
After Reading won the Second Division in 1994 and were promoted, the Taylor Report’s all-seater requirement made converting Elm Park impractical. The club
selected a former council landfill site at Smallmead, bought for £1, with stadium development helping fund the A33 relief road. The new ground could also
support leisure ventures and shared use, including by rugby clubs. An earlier proposed move near GWR stations had been blocked by the railway. Reading have
played at the Madejski Stadium since
</item 12>

<item 13>
New Earswick
072380 ° W ﻿ / 53.992020 ; - 1.072380 New Earswick is a model village and civil parish in the unitary authority of City of York in North Yorkshire , England ,
near the River Foss , north of York and south of Haxby . According to the 2001 census the parish had a population of 2,812 , reducing to 2,737 at the 2011
Census . Before 1996 it had been part of the Ryedale district . Contents ( hide ) 1 History 2 Governance 3 Community 4 Geography 5 Economy 6 Transport 7
Education 8 Religious sites 9 Sport 10 Gallery 11 References 12 External links History ( edit ) The village of New Earswick was built as a genuine mixed
community . There was housing for both workers and managers , in a green setting with gardens for each home with its own 2 fruit trees . It was founded by the
York philanthropist , Joseph Rowntree , who was quoted as saying , `` I do not want to establish communities bearing the stamp of charity but rather of rightly
ordered and self governing communities '' .
</item 13>

<item 14>
New Earswick
Steve Webster , 10 times FIM Sidecar World Championships , world champion was born and raised in the village. . Gallery ( edit ) Views of New Earswick The Folk
Hall in New Earswick White Rose Avenue in New Earswick Westfield Beck behind housing on the west of New Earswick References ( edit ) Jump up ^ `` Civil Parish
population 2011 '' . Neighbourhood Statistics . Office for National Statistics . Retrieved 19 February 2016 . Jump up ^ `` Village History '' . Retrieved 12
December 2010 . Jump up ^ `` Village planning '' . Retrieved 12 December 2010 . Jump up ^ `` New Earswick : a village of new ideas '' . BBC . Retrieved 29 March
2014 . Jump up ^ `` Couoncillors '' . Retrieved 12 December 2010 . ^ Jump up to : `` Village Information '' ( PDF ) . Archived from the original ( PDF ) on 4
October 2013 . Retrieved 12 December 2010 .
</item 14>

<item 15>
New Earswick
The catchement area for the secondary school is from the village itself , Huntington , The Groves and the villages of Haxby and Wigginton . Religious sites (
edit ) In 1914 the Anglican church of St. Andrew 's was built on the edge of the parish . The church was extended in 1939 to cater for the new housing in South
Huntington just across the River Foss . A Methodist chapel and meeting house for the Society of Friends were added later . St. Andrew 's Church is now part of
the ecclesiastical parish of Huntington and New Earswick . Sport ( edit ) New Earswick Cricket Club play at the recreation ground on White Rose Avenue . As of
2014 their two teams will play in Division 3 ( South ) and Division 4 ( Central ) of the York and District Senior Cricket League . The recreation ground is
shared with New Earswick All Blacks , an open age rugby league club that was founded in the 1980s and currently play in The Pennines Amateur Rugby League
competition , in 2013 / 4 , playing in the Championship ( the second tier ) .
</item 15>

<item 16>
Sir Gawain and the Green Knight
The parallels between this story and Gawain 's make this area a likely candidate for the journey . Gawain 's trek leads him directly into the centre of the
Pearl Poet 's dialect region , where the candidates for the locations of the Castle at Hautdesert and the Green Chapel stand . Hautdesert is thought to be in
the area of Swythamley in northwest Midland , as it lies in the writer 's dialect area and matches the topographical features described in the poem . The area
is also known to have housed all of the animals hunted by Bertilak ( deer , boar , fox ) in the 14th century . The Green Chapel is thought to be in either Lud
's Church or Wetton Mill , as these areas closely match the descriptions given by the author .
</item 16>

<item 17>
Sir Gawain and the Green Knight
As J.R.R. Tolkien and E.V. Gordon , after reviewing the text 's allusions , style , and themes , concluded in 1925 : He was a man of serious and devout mind ,
though not without humour ; he had an interest in theology , and some knowledge of it , though an amateur knowledge perhaps , rather than a professional ; he
had Latin and French and was well enough read in French books , both romantic and instructive ; but his home was in the West Midlands of England ; so much his
language shows , and his metre , and his scenery . The most commonly suggested candidate for authorship is John Massey of Cotton , Cheshire . He is known to
have lived in the dialect region of the Pearl Poet and is thought to have written the poem St. Erkenwald , which some scholars argue bears stylistic
similarities to Gawain . St. Erkenwald , however , has been dated by some scholars to a time outside the Gawain poet 's era . Thus , ascribing authorship to
John Massey is still controversial and most critics consider the Gawain poet an unknown .
</item 17>

<item 18>
New Earswick
Economy ( edit ) Unlike the villages of Port Sunlight , Saltaire and Bournville the village was not designed specifically for the workforce of the nearby Joseph
Rowntree Cocoa Works although some do earn their living at the factory which was taken over by Swiss firm , Nestle . Transport ( edit ) Transdev York operate a
bus service that stops in the village as part of the Askham Bar to Clifton Moor route . First Group operate two bus services that stop in the village as part of
the Wigginton to Acomb and Haxby to York City Centre routes . New Earswick was served by Earswick railway station on the York to Beverley Line between 1847 and
1965 . Education ( edit ) There are both primary and secondary schools in New Earswick . New Earswick Primary School was built in 1912 . The primary school is
one of eight Integrated Children 's Centres in York . Joseph Rowntree School is a secondary school and was built in 1941 . In 2006 , the Joseph Rowntree School
secured £ 27million for a complete rebuild that was completed in late 2009 .
</item 18>

<item 19>
New Earswick
There never has been , although the Sports Club obtained a drink 's license in the 1980s . Governance ( edit ) New Earswick is part of the Huntington & New
Earswick Ward of the City of York Council . As of 2010 it is represented by Keith Hyman , Keith Orrel and Carol Runciman who are all members of the local
Liberal Democrat Party . A Parish Council was created in 1934 consisting of ten elected councillors and a clerk . Community ( edit ) There is a local community
centre , the Folk Hall , which hosts activities such as keep - fit , yoga , snooker , and a junior youth club . New Earswick has recreational facilities ,
including a swimming pool ( due for closure without public consultation ) , tennis courts and football , rugby and cricket pitches at the New Earswick Sports
and Social Club . There were two open access play areas close to the Folk Hall , including a hard surface play area which have recently been bulldozed for a
development of houses .
</item 19>

<item 20>
New Earswick
The first 28 houses were built between 1902 and 1904 by the architect Raymond Unwin , after which the Joseph Rowntree Village Trust ( now the Joseph Rowntree
Housing Trust ) was established to continue building and manage the new village . The Joseph Rowntree Housing Trust is part of the Joseph Rowntree Foundation .
The village had contemporaries such as Bournville , Saltaire , Port Sunlight and others . This was in sharp contrast to the slums that had developed in York and
other cities during the previous century , the deprivation of which had been revealed in Seebohm Rowntree 's report of 1901 , entitled Poverty : a study of town
life . It revealed appalling statistics of dark , overcrowded and insanitary housing . As a result of the report , Joseph Rowntree 's conviction that it must be
possible to provide better housing for people on low incomes led him to acquire 150 acres of land near the village of Earswick , two and a half miles to the
north of the centre of York .
</item 20>
=== END ITEM id=822c0fa707951e5f ===
