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

=== ITEM id=5150778330a47853 ===
Gold sentences and facts:
Sentence 0: Migene González-Wippler is a Puerto Rican new-age author and a leading expert on the Afro-Caribbean religion of Santería.
  Fact 0.0: Migene González-Wippler is a Puerto Rican.
  Fact 0.1: Migene González-Wippler is a new-age author.
  Fact 0.2: Migene González-Wippler is a leading expert on the Afro-Caribbean religion of Santería.
Sentence 1: Santería, also known as Regla de Ochá, La Regla de Ifá, or Lucumi, is an Afro-American religion of Caribbean origin that developed in the Spanish Empire among West African descendants.
  Fact 1.0: Santería is also known as Regla de Ochá.
  Fact 1.1: Santería is also known as La Regla de Ifá.
  Fact 1.2: Santería is also known as Lucumi.
  Fact 1.3: Santería is an Afro-American religion.
  Fact 1.4: Santería is a religion of Caribbean origin.
  Fact 1.5: Santería developed in the Spanish Empire.
  Fact 1.6: Santería developed among West African descendants.

Retrieved items:
<item 1>
Ovambo people
The Ovambo people, also called Aawambo, Ambo, Aawambo (Ndonga) or Ovawambo (Kwanyama), are a Southern African tribal ethnic group.

 They are the largest ethnic group of Namibia, found in its northern regions and more often called Ovambo.

 They are also found in southern Angolan province of Cunene where the name Ambo is more common.

 The Ovambo consist of a number of kindred Bantu ethnic tribes who inhabit what was formerly called Owamboland.

 Accounting for about fifty percent of the Namibian population, the Ovambo are its largest ethnic group.

 In Angola, they are a minority, accounting for about two percent of the total Angolan population.
</item 1>

<item 2>
Chiguata District
Chiguata is a district located in the Arequipa province, 30 km away from the city of Arequipa, Peru, on the slopes of the volcano Pikchu Pikchu (where at its
summit pre-Inca worshipped remains and artifacts have been found).

 The name "chiguata" comes from the Quechua words "chiri" meaning "cold" and "wata" meaning "year" (cold all year).

 Ancient Chiguata was inhabited by the local natives until the arrival of Spanish influence in charge of the emissary Diego Hernández de Córdova in 1540.

 Soon after, the construction of a small plaza was initiated, and according to the Dominican religious order and local sources, the plaza's "Templo del Espíritu
Santo" ("Sacred Spirit temple") along with its domes and lateral cover was not begun until 1739.

 The design of the temple is quite interesting, with two angels in feathered nightwear and their arms lifted vertically, separated by twelve fringes of
rectangular flowers which add to the whole decoration of the temple.
</item 2>

<item 3>
Mazahua language
The Mazahua language is an indigenous language of Mexico, spoken in the country's central states by the ethnic group that is widely known as the Mazahua but
calls itself the Hñatho.

 It is a Mesoamerican language and has many of the traits of the Mesoamerican Linguistic Area.

 In 2003, along with some 62 other indigenous languages, it was recognised by a statutory law of Mexico (General Law of Linguistic Rights of the Indigenous
Peoples) as an official language in the Federal District and the other administrative divisions in which it is spoken, and on an equal footing with Spanish.

 The largest concentration of Mazahua is found in the municipality of San Felipe del Progreso, State of México, near Toluca.
</item 3>

<item 4>
Lucille Watahomigie
Lucille Watahomigie (born 1945 in Valentine, Arizona) is a Hualapai educator and linguist and native speaker of the Hualapai language.

 After receiving her bachelor's degree in elementary education from Northern Arizona University, she returned to the Hualapai community of Peach Springs and
became a teacher at the Peach Springs School.

 She went on to receive her master's degree at the University of Arizona, where she then worked as a professor for three years before returning to the Hualapai
Nation in 1975 to found the Hualapai bilingual and bicultural education program in response to community demand.

 In 1982, she co-authored the first full reference grammar of her language, "Hualapai Reference Grammar", as well as a dictionary, and was instrumental in
developing a practical orthography for Hualapai.

 In 1987, she founded the American Indian Language Development Institute at the University of Arizona, resulting in the linguistic training of many indigenous
language educators and promoting the development and revitalization of native languages in Arizona and throughout the country.
</item 4>

<item 5>
Ewe people
The Ewe people (Ewe: "Eʋeawó" , lit.

 "Ewe people"; or " Eʋedukɔ́ ", lit.

 "Ewe nation","Eʋenyigba" Eweland;) are an African ethnic group.

 They are the largest ethnic group in Togo (32%), the third largest ethnic group in Ghana (14%), and are a minority ethnic group in southern Benin, Ivory Coast
and Nigeria.

 They speak the Ewe language (Ewe: "Eʋegbe" ) which belongs to the Niger-Congo family of languages.

 They are related to other speakers of Gbe languages, such as, the Fon, Gen, Phla Phera, and the Aja people of Togo and Benin.
</item 5>

<item 6>
Ethnic religion
In religious studies, ethnic religion (or indigenous religion) is the expression of religion associated with a particular ethnic group.

 Ethnic religions are often distinguished from religions which claim to not be limited in ethnic or national scope, such as Christianity or Islam.

 Ethnic religions do not have to be excluded to independent religions.

 Some localized denominations of global religions are practiced solely by certain ethnic groups, with ethnic groups like the Assyrians following a unique
denominational structure of Christianity known as the Assyrian Church of the East.
</item 6>

<item 7>
Chiribaya Dog
The Chiribaya Dog (Spanish: "perro Chiribaya" ) or Peruvian shepherd dog ("perro pastor Peruano ") was a pre-Columbian breed of dog from the southwest of Peru,
identified by the 42 mummies discovered by anthropologist Sonia Guillén Oneglio in the Ilo District, Moquegua Region, on the south coast of Peru.

 It has been established that it was a llama herding dog.

 The dogs were not only an important part of the social structure of the ancient Peruvians, but they received special treatment after death as well.

 The dog variety has been referred to in various Spanish-language documentaries under different terms, such as "el perro pastor Chribaya" ('the Chiribaya
shepherd dog') and "pastor Peruano " ('Peruvian shepherd'), though the ancient Peruvians did not keep sheep.

 Its original name is unknown.
</item 7>

<item 8>
Awithlaknannai Mosona
Awithlaknannai Mosona is a two-player strategy board game from the Zuni Native American Indian tribe of New Mexico, United States.

 It is unknown how old the game is.

 The game was described by Stewart Culin in his book "Games of the North American Indians Volume 2: Games of Skill" (1907).

 In this book, it was named Awithlaknan Mosona.

 Awithlaknannai Mosona resembles another Zuni board game called Kolowis Awithlaknannai (Fighting Serpents) with few minor differences.

 The former having a smaller board, and depending upon the variant, it also has less lines joining the intersection points.

 The rules are the same.

 Awithlaknannai Mosona belongs to the draughts and Alquerque family of games as pieces hop over one another when capturing.

 It is actually more related to Alquerque, since the board is made up of intersection points and lines connecting them.
</item 8>

<item 9>
Oku people (Sierra Leone)
The Oku people, also commonly known as Oku Mohammedans or "Aku Mohammedans"in Sierra Leone and as the "Aku Marabou" or "Oku Marabou" in the Gambia, are an
ethnic group in Sierra Leone and the Gambia.

 The Oku people are the descendants of liberated Africans of Yoruba descent from Southwest Nigeria who were liberated or came to Sierra Leone as settlers in the
mid 19th century and formed a distinctive ethnic group The Oku are virtually all Muslims and are known for their conservative muslim population.

 The British colonial government provided official recognition to the Oku Mohammedan community as a distinctive community in Sierra Leone.

 Although the Sierra Leone government officially considered the Oku people as members of the Creole ethnic group, many Sierra Leoneans consider the Oku people
as a distinctive ethnic group.
</item 9>

<item 10>
Awithlaknannai Mosona
It is thought that the Spanish had brought Alquerque to the American Southwest, and Awithlaknannai Mosona may have been an evolution from Alquerque.

 However, in Stewart Culin's 1907 book, the Zunis claim that they had adopted a hunt game from Mexico similar to Catch the Hare and the Fox games of Europe, and
transformed it into Awithlaknannai Mosona.

 In these games, one player has more pieces over the other, however, the other player's piece has more powers.

 The Zuni's equalized the numbers of pieces and their powers, and also may have transformed the board making its length far exceed its width.

 Diagonal lines also replaced orthogonal lines altogether.

 However, the hunt game from Mexico may have used an Alquerque board even though the game mechanics of their new game, Awithlaknannai Mosona, were completely
different.
</item 10>

<item 11>
First North Americans
The novels take into account new developments in North American archaeology such as the discovery of Kennewick Man and the development of the coastal-route
model as a possible alternative or supplement to overland migration across Beringia.
</item 11>

<item 12>
Maléku language
The Maléku Jaíka language, also called Guatuso, Watuso-Wétar, and Guetar, is an indigenous language of north central Costa Rica.

 It is a Chibchan language and Votic language spoken by around 300 to 750 indigenous Maléku people.

 This language is considered to be endangered according to The Endangered Languages Project.

 Corobicí is possibly a dialect.
</item 12>

<item 13>
Migene González-Wippler
Migene González-Wippler is a Puerto Rican new-age author and a leading expert on the Afro-Caribbean religion of Santería.

 González-Wippler was born in Puerto Rico and has degrees in psychology and anthropology from the University of Puerto Rico and from Columbia University.

 In addition to her solid background in social sciences she has also worked as a science editor for the Interscience Division of John Wiley, the American
Institute of Physics, and the American Museum of Natural History, and as an English editor for the United Nations in Vienna, where she resided for many years.

 She is a cultural anthropologist and lectures frequently at universities and other educational institutions.

 She also has contributed extensively to the Institute of Puerto Rican Culture's collection, especially when it comes to Santeria and its practices, beliefs and
organization.
</item 13>

<item 14>
Norma Guillard
Norma Guillard Limonta is a Cuban social psychologist and adjunct lecturer at the University of Havana.

 She is a co-founder of Grupo Oremi, a now defunct lesbian discussion group in Cuba.

 Her academic works borders on gender, sexuality, race and identity.

 Guillard is a foundation member of the Cuban branch of La Articulacion Regional de Afrodescendientes de Latinoamerica y el Caribe, a joint regional discussion
group composed of individuals of African descent in Latin America and the Caribbean.
</item 14>

<item 15>
Cora language
Cora is an indigenous language of Mexico of the Uto-Aztecan language family.

 It is spoken by the ethnic group that is widely known as the Cora but who refer to themselves as "Naáyarite".

 The Cora inhabit the northern sierra of the Mexican state Nayarit which is named after its indigenous inhabitants.

 Cora is a Mesoamerican language and shows many of the traits defining the Mesoamerican Linguistic Area.

 Under the General Law of Linguistic Rights of the Indigenous Peoples it is recognized as a "national language" along with 62 other indigenous languages and
Spanish which have the same "validity" in Mexico .
</item 15>

<item 16>
Achomawi
In anthropology, Achomawi (also Achumawi, Ajumawi and Ahjumawi) are the northerly nine (out of eleven) bands of the Pit River tribe of Native Americans who
lived in what is now northeastern California in the United States.

 These nine autonomous bands (also called "tribelets") of the Pit River Indians spoke various dialects of one common language, and the other two bands spoke
dialects of a related language, called Atsugewi.

 The name "Achomawi" means river dwelling (from ajumma, "river") and the band historically inhabited the Fall River Valley and the Pit River from the south end
of Big Valley Mountains, westerly to Pit River Falls.
</item 16>

<item 17>
Ghegs
The Ghegs or Gegs (Albanian: "Gegët" ) are one of two major ethnic subgroups of Albanians (the other being the Tosks) differentiated by their cultural,
linguistic, social and religious characteristics.

 The Ghegs live in Albania (north of the Shkumbin river), Kosovo, Macedonia and Montenegro.

 The name Gheg is derived from the term initially used by Orthodox population of pre-Ottoman Albania for confessional denotation when referring to their
Catholic neighbors who converted to Catholicism to better resist the Orthodox Serbs.

 The Ghegs speak Gheg Albanian, one of the two main dialects of Albanian language.

 The social organization of the Ghegs was traditionally tribal, with several distinct tribal groups of Ghegs.
</item 17>

<item 18>
Church of the Guanche People
The Church of the Guanche People (Spanish: "Iglesia del Pueblo Guanche" ) is a religious organisation, founded in 2001 in the city of San Cristóbal de La Laguna
(Tenerife, Canary Islands, Spain).

 It aims to perpetuate and spread the pagan religion of the ancient Guanche people.
</item 18>

<item 19>
Santería
Santería, also known as Regla de Ochá, La Regla de Ifá, or Lucumi, is an Afro-American religion of Caribbean origin that developed in the Spanish Empire among
West African descendants.

 "Santeria" is a Spanish word that means the "worship of saints".

 Santería is influenced by and syncretized with Roman Catholicism.

 Its sacred language, a variety of Yoruba, is the Lucumí language.
</item 19>

<item 20>
Guanche mummies
Guanche mummies are the intentionally desiccated remains of members of the indigenous Guanche people of the Canary Islands.

 The majority of Guanche mummies were made during the eras prior to Spanish settlement of the area in the 15th century.

 The methods of embalming are similar to those that were used by the Ancient Egyptians, though fewer mummies remain from the Guanche due to looting and
desecration.
</item 20>
=== END ITEM id=5150778330a47853 ===

=== ITEM id=883c5c609774da06 ===
Gold sentences and facts:
Sentence 0: Haunted is the second album by American singer-songwriter Poe, released in 2000 (see 2000 in music) after a five-year hiatus from her debut album "Hello" in 1995.
  Fact 0.0: Haunted is the second album by American singer-songwriter Poe.
  Fact 0.1: Haunted was released in 2000.
  Fact 0.2: Haunted was released after a five-year hiatus from Poe's debut album 'Hello', which came out in 1995.
Sentence 1:  The self-produced album was created as a tribute to her father, and counterpart to her brother Mark Z. Danielewski's novel "House of Leaves".
  Fact 1.0: Haunted was self-produced.
  Fact 1.1: Haunted was created as a tribute to Poe's father.
  Fact 1.2: Haunted was created as a counterpart to the novel 'House of Leaves' by Poe's brother Mark Z. Danielewski.
Sentence 2:  A bestseller, it has been translated into a number of languages, and is followed by a companion piece, "The Whalestoe Letters".
  Fact 2.0: Haunted is a bestseller.
  Fact 2.1: Haunted has been translated into a number of languages.
  Fact 2.2: Haunted is followed by a companion piece, 'The Whalestoe Letters'.

Retrieved items:
<item 1>
The Father-Thing (collection)
The Father-Thing is a collection of science fiction stories by American writer Philip K. Dick.

 It was first published by Gollancz in 1989 and reprints Volume III of "The Collected Stories of Philip K. Dick".

 It had not previously been published as a stand-alone volume.

 Many of the stories had originally appeared in the magazines "If", "Science Fiction Adventures", "Science Fiction Stories", "Orbit", "Fantasy and Science
Fiction", "Imagination", "Future", "Galaxy Science Fiction", "Beyond Fantasy Fiction", "Satellite", "Science Fiction Quarterly" and "Imaginative Tales".
</item 1>

<item 2>
The entries profile the Undying Ones’ two-headed demon leader, the Nameless One, and diverse cultural figures: novelist Leonard Cohen; writers Paul Scott, John
Eric Holmes, Douglas Hill, and Tatsuhiro Ōshiro; artists Ash Lieb and Scott Treleaven; translator William Scott Wilson; tailor Leonard Logsdail; and Kenyan
editor Billy Kahora. They also describe novels and literary projects, including House of Leaves, Simon Bloom, Tongan literature, and the Raj Quart
</item 2>

<item 3>
The Padlock
The Padlock is a two-act 'afterpiece' opera by Charles Dibdin.

 The text was by Isaac Bickerstaffe.

 It debuted in 1768 at the Drury Lane Theatre in London as a companion piece to "The Earl of Warwick".

 It partnered other plays before a run of six performances in tandem with "The Fatal Discovery" by John Home.

 "The Padlock" was a success, largely due to Dibdin's portrayal of Mungo, a blackface caricature of a black servant from the West Indies.

 The company took the production to the United States the next year, where a portrayal by Lewis Hallam, Jr. as Mungo met with even greater accolades.

 The libretto was first published in London in 1768 (?)

 and in Dublin in 1775.

 The play remained in regular circulation in the U.S. as late as 1843.

 It was revived by the Old Vic Company in London and on tour in the UK in 1979 in a new orchestration by Don Fraser and played in a double-bill with Garrick's
"Miss In Her Teens".
</item 3>

<item 4>
Brothers in Arms (Bujold novel)
Brothers in Arms is a science fiction novel by American writer Lois McMaster Bujold, part of the Vorkosigan Saga.

 It was the fifth book published in the series, and is the twelfth story, including novellas, in the internal chronology of the series.

 "Brothers in Arms" was first published by Baen Books in January 1989, and is included in the 2002 omnibus "Miles Errant".
</item 4>

<item 5>
The entries cover magic effects; Harry Potter creatures, many drawn from folklore; Karen Joy Fowler’s Nebula-winning story “Always”; and the no-fee Writers of
the Future contest. Several focus on Isaac Asimov: his prolific career and “The Last Question”; the Robot City and Robots and Aliens novel series; and his
twelve-volume Magical Worlds of Fantasy anthologies, including “Witches” and “Wizards.” Other anthologies include Jewish science fiction collection “Wandering
Stars”; “
</item 5>

<item 6>
The Frost King
"The Frost King" was a short story about King Jack Frost written by 11-year-old Helen Keller.

 Keller's teacher, Anne Sullivan, had mentioned that the autumn leaves were "painted ruby, emerald, gold, crimson, and brown," and Keller, by her own account,
imagined fairies doing the work.

 Keller wrote a story about how a cask of jewels, being transported by fairy servants, had melted in the sun and covered the leaves.

 As a birthday gift, Keller sent the story to Michael Anagnos, head of the Perkins School for the Blind, who published the story in "The Mentor," the Perkins
alumni magazine.

 It was picked up by "The Goodson Gazette", a journal on deaf-blind education, based in Virginia.
</item 6>

<item 7>
Oscar Wilde’s philosophical novel *The Picture of Dorian Gray* first appeared in 1890; its magazine editor secretly cut about 500 words. Reviewers condemned it,
and Wilde defended the work before revising it for book publication. Its handsome, wealthy Victorian hero loves Sibyl Vane and is influenced by artist Basil and
cynical Lord Henry. Adaptations include Danish (1910) and German (1917) silent films, a 1945 MGM film starring Hurd Hatfield
</item 7>

<item 8>
Uncle Wiggily in Connecticut
"Uncle Wiggily in Connecticut" is a short story by J. D. Salinger, which appears in his collection "Nine Stories".

 It was originally published in the March 20, 1948 issue of "The New Yorker".
</item 8>

<item 9>
Epic Pooh
"Epic Pooh" is a 1978 article by the British science fiction writer Michael Moorcock, which reviews the field of epic fantasy, with a particular focus on epic
fantasy written for children.

 In it Moorcock critiques J. R. R. Tolkien's "The Lord of the Rings" for its politically conservative assumptions and for being escapist literature.
</item 9>

<item 10>
James Poe
James Poe (October 4, 1921 – January 24, 1980) was an American film and television screenwriter.

 He is best known for his work on the movies "Around the World in 80 Days" for which he jointly won an Academy Award in 1956, "Cat on a Hot Tin Roof", "Summer
and Smoke", "Lilies of the Field", and "They Shoot Horses, Don't They?

".
</item 10>

<item 11>
Incest: From a Journal of Love
Incest: From a Journal of Love: The Unexpurgated Diary of Anaïs Nin (1932–1934) is a 1992 non-fiction book by Anaïs Nin.

 It is a continuation of the diary entries first published in "Henry and June: From the Unexpurgated Diary of Anaïs Nin".

 It features Nin's relationships with writer Henry Miller, his wife June Miller, the psychoanalyst Otto Rank, her father Joaquín Nin, and her husband Hugh
Parker Guiler.

 She also copied some of her correspondence with these people into her diary.

 Much of this book was written in English, although those of her letters which were originally written in French and Spanish were translated.

 Most of this diary takes place in France, particularly Clichy, Paris and Louveciennes.
</item 11>

<item 12>
Anaïs Nin (1903–1977), a French-born writer of Cuban parentage, produced journals, novels, essays, criticism, stories, and erotica; much of her work appeared
posthumously. Her published diary began in 1914 as a letter to her absent father. Unexpurgated diary volumes include *Henry and June* (1931–32), *Incest*
(1932–34), *Fire* (1934–37), and *Nearer
</item 12>

<item 13>
A Predicament
"A Predicament" is a humorous short story by Edgar Allan Poe, usually combined with its companion piece "How to Write a Blackwood Article."

 It was originally titled "The Scythe of Time".

 The paired stories parody the Gothic sensation tale, popular in England and America since the early 19th century.
</item 13>

<item 14>
Haunted (Poe album)
Haunted is the second album by American singer-songwriter Poe, released in 2000 (see 2000 in music) after a five-year hiatus from her debut album "Hello" in
1995.

 The self-produced album was created as a tribute to her father, and counterpart to her brother Mark Z. Danielewski's novel "House of Leaves".
</item 14>

<item 15>
The entries survey literature, theatre, film, music, and curiosities: French Decadence favored artifice and excess; Camus staged Dostoyevsky’s *The Possessed*
in 1959; Algren won the 1950 National Book Award; Poe satirized Gothic fiction; Moorcock wrote Elric and science-fiction novels; Nin’s diaries and erotica
appeared partly posthumously. Wilde’s *Dorian Gray* faced censorship and condemnation. Verne’s
</item 15>

<item 16>
The Pig, or Václav Havel's Hunt for a Pig
The Pig, or Václav Havel's Hunt for a Pig is the final work by Václav Havel, co-authored by Vladimír Morávek.

 The English translation is by Edward Einhorn .

 Originally a short dialogue from 1987 (entitled simply "The Pig") and printed in a samizdat, the piece is a comic (and true) story of Václav Havel’s efforts to
hold a pig roast for his friends.
</item 16>

<item 17>
The Picture of Dorian Gray
The Picture of Dorian Gray is a philosophical novel by Oscar Wilde, first published complete in the July 1890 issue of "Lippincott's Monthly Magazine".

 The magazine's editor feared the story was indecent, and without Wilde's knowledge, deleted roughly five hundred words before publication.

 Despite that censorship, "The Picture of Dorian Gray" offended the moral sensibilities of British book reviewers, some of whom said that Oscar Wilde merited
prosecution for violating the laws guarding the public morality.

 In response, Wilde aggressively defended his novel and art in correspondence with the British press, although he personally made excisions of some of the most
controversial material when revising and lengthening the story for book publication the following year.
</item 17>

<item 18>
The Spectre Knight
The Spectre Knight is a one-act "fanciful operetta" with a libretto by James Albery and music by Alfred Cellier.

 It was first performed on 9 February 1878 at the Opera Comique by the Comedy Opera Company as a companion piece to "The Sorcerer".

 The piece continued to run until 23 March 1878 and was revived by the company from 28 May 1878 to 10 August 1878 as a companion piece to "H.M.S. Pinafore".

 The piece had a run in New York in 1880 and was toured in Britain and America.
</item 18>

<item 19>
Edgar Allan Poe’s humorous “A Predicament,” originally “The Scythe of Time,” parodies Gothic sensation tales and is often paired with “How to Write a Blackwood
Article.” British writer Michael Moorcock (born 1939), famed for Elric, wrote the science-fiction novels *Behold the Man* (expanded from a 1966 novella; title
from John’s Gospel), *The Final Programme*, *The Warlord of the Air* (1971; an
</item 19>

<item 20>
Nearer the Moon
Nearer the Moon: From a Journal of Love (full title "Nearer the Moon: From a Journal of Love, the Unexpurgated Diary of Anaïs Nin (1937–1939)") is a 1996 book
based upon material excerpted from the unpublished diaries of Anaïs Nin.

 It corresponds temporally to part of Nin's published diaries.

 It consists mainly of material that was left out of the published version because it would have hurt people involved or their relationships with Anaïs Nin had
it been published at the time.
</item 20>
=== END ITEM id=883c5c609774da06 ===

=== ITEM id=dd9734546bf93221 ===
Gold sentences and facts:
Sentence 0: Taron Egerton as Johnny , a teenage gorilla who wants to sing , though his father would rather have him follow his criminal footsteps .
  Fact 0.0: Taron Egerton plays Johnny.
  Fact 0.1: Johnny is a teenage gorilla.
  Fact 0.2: Johnny wants to sing.
  Fact 0.3: Johnny's father would rather have him follow his criminal footsteps.

Retrieved items:
<item 1>
Sing (2016 American film)
Toronto Sun . Retrieved September 12 , 2016 . Jump up ^ `` Sing - Full Cast and Credits '' . Hollywood.com . Retrieved November 30 , 2016 . Jump up ^ Weintraub
, Steve ' Frosty ' ( 2016 - 12 - 19 ) . `` Garth Jennings on Getting Edgar Wright and Wes Anderson to Provide Voices in ' Sing ' '' . Collider . Retrieved 2017
- 11 - 09 . Jump up ^ `` ' Despicable Me 3 ′ Set For June 2017 Release ; ' Dr. Seuss ' How The Grinch Stole Christmas ' Arrives Five Months Later '' . Deadline
. January 15 , 2014 . Retrieved January 16 , 2014 . Jump up ^ Hopewell , John ( January 8 , 2014 ) . `` France Fights Bidding War to Lure Hollywood Filmmakers
'' . Variety . Retrieved January 9 , 2014 . Universal now has `` Max '' and `` Lunch '' set up at Illumination MacGuff .
</item 1>

<item 2>
Sing (2016 American film)
Scarlett Johansson as Ash , a teenage porcupine punk rocker who takes part in an alternative - rock music duo with her boyfriend Lance . John C. Reilly as Eddie
Noodleman , a sheep and Buster 's friend who doubts the future of the theater . Tori Kelly as Meena , a teenage elephant with an exquisite singing voice and
severe stage fright . Taron Egerton as Johnny , a teenage gorilla who wants to sing , though his father would rather have him follow his criminal footsteps .
Jennifer Saunders as Nana Noodleman , a sheep and Eddie 's grandmother who was a singer in her glory days . Jennifer Hudson as Young Nana Garth Jennings as Miss
Crawly , an elderly iguana with a glass eye who is Buster 's administrative assistant . Peter Serafinowicz as Big Daddy , a gorilla gang leader who wants his
son Johnny to follow in his crime business . Nick Kroll as Gunter , a passionate dancing pig who is partnered with Rosita for the show . Beck Bennett as Lance ,
a porcupine and Ash 's boyfriend .
</item 2>

<item 3>
Sing (2016 American film)
Universal now has `` Max '' and `` Lunch '' set up at Illumination MacGuff . Jump up ^ Kilday , Gregg ( December 9 , 2016 ) . `` Illumination 's Chris
Meledandri Talks Success Secrets , Rumors He 'll Head DreamWorks '' . The Hollywood Reporter . Retrieved January 22 , 2017 . Jump up ^ Keslassy , Elsa ( 2
December 2016 ) . `` Oscar 's French Animation Connection Draws on Deep Talent Pool '' . Jump up ^ Grobar , Matt ( December 5 , 2016 ) . `` ' Sing ' Director
Garth Jennings On Working With `` Wizards , '' The Learning Curve Of His Feature Animation Debut `` . Deadline . Retrieved December 7 , 2016 . Jump up ^ Hammond
, Pete ( August 23 , 2016 ) . `` Universal & Illumination To Launch ' Sing ' With Live Jennifer Hudson And Tori Kelly Performances At Toronto '' . Deadline .
Retrieved September 11 , 2016 . Jump up ^ McClintock , Pamela ( January 15 , 2014 ) .
</item 3>

<item 4>
Sing (2016 American film)
Seuss ' The Grinch ( 2018 ) Franchises Despicable Me ( 2010 -- present ) People Chris Meledandri See also Despicable Me Minion Mayhem Mac Guff Illumination Mac
Guff Films directed by Garth Jennings The Hitchhiker 's Guide to the Galaxy ( 2005 ) Son of Rambow ( 2007 ) Sing ( 2016 ) 2010s portal Cartoon portal Animation
portal Film in the United States portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Sing_(2016_American_film)&oldid=837851173 '' Categories :
2016 films English - language films 2016 3D films 2016 computer - animated films 2010s American animated films 2010s musical comedy films American children 's
animated comedy films American computer - animated films American musical comedy films American films Animated films about animals Films about competitions
Films set in a theatre Films featuring anthropomorphic characters Films directed by Garth Jennings Jukebox musical films Illumination Entertainment animated
films Universal Pictures films Universal Pictures animated films Hidden categories : Pages using multiple image with manual scaled images Pages using div col
without cols and
</item 4>

<item 5>
*Sing* (2016) features Matthew McConaughey as theater owner Buster Moon and a cast of animal performers: Scarlett Johansson as punk porcupine Ash, Tori Kelly as
stage-frightened elephant Meena, Taron Egerton as aspiring singer gorilla Johnny, and Reese Witherspoon as pig Rosita. Other roles include sheep Eddie (John C.
Reilly), Nana (Jennifer Saunders), assistant Miss Crawly (Garth Jennings), dancing pig Gunter (
</item 5>

<item 6>
Sing (2016 American film)
Jump up ^ Brian Truitt ( December 20 , 2016 ) . `` Review : Animated ' Sing ' is a poppy treat ( and Matthew McConaughey sings ! ) '' . USA Today . Retrieved
March 19 , 2017 . Jump up ^ Katie Walsh ( December 20 , 2016 ) . `` Packed with pop tunes , ' Sing ' discovers the simple fun in putting on a show '' . Los
Angeles Times . Retrieved March 19 , 2017 . Jump up ^ Bill Goodykoontz ( December 21 , 2016 ) . `` ' Sing ' has too much filler , not enough hits '' . The
Arizona Republic . Retrieved March 19 , 2017 . Jump up ^ `` TIFF 2016 : Sing Review - HeyUGuys '' . Retrieved September 21 , 2016 . Jump up ^ Peter Debruge (
September 11 , 2016 ) . `` Film Review : ' Sing ' '' . Variety . Retrieved March 19 , 2017 .
</item 6>

<item 7>
Sing (2016 American film)
It 's a tale that might not be particularly thought - provoking but sure is toe - tapping . '' In her review for the Los Angeles Times , Katie Walsh called Sing
, `` a cute movie with genuinely funny moments ( keep an eye out for the koala car wash ) , and some great tunes to boot . '' The Arizona Republic 's Bill
Goodykoontz was rather mixed about the movie in his review and overall said , `` Sing is like an album with a good song here and there , but too much filler and
not enough hits . '' Reviewing the version of the film screened at the Toronto International Film Festival , Stefan Pape of the British website HeyUGuys gave
the film a mixed review of 2 / 5 , stating that `` Garth Jennings 's Sing effectively acknowledges early on that it 's following a completely unoriginal formula
, and yet carries on regardless . '' While Peter Debruge of Variety , who also saw the film during the same festival , did not find the subplots to have any ``
profound life lessons , '' he overall praised Jennings ' direction , the cast 's voice performances and the film 's silliness .
</item 7>

<item 8>
Sing (2016 American film)
Despite an interruption by Judith , Ash sings her original rock song `` Set It All Free . '' Mike returns to the show and sings Frank Sinatra 's `` My Way . ''
Meena finally overcomes her fears and sings Stevie Wonder 's `` Do n't You Worry ' bout a Thing , '' which literally brings down the house . The show becomes a
success and impresses Nana , who was in the audience . Nana buys the lot and the theater is rebuilt and reopened . Voice cast ( edit ) Matthew McConaughey ,
Reese Witherspoon , Scarlett Johansson , Tori Kelly , Taron Egerton , and Nick Kroll at the film 's premiere at the Toronto International Film Festival .
Matthew McConaughey as Buster Moon , an optimistic koala who plans to save his theater from closure by holding a singing competition . Reese Witherspoon as
Rosita , a pig who gave up her teenage music dreams to become a devoted wife to Norman , and mother to their 25 piglets . Seth MacFarlane as Mike , an arrogant
street musician mouse with a big Frank Sinatra-esque voice .
</item 8>

<item 9>
Sing (2016 American film)
Accolades ( edit ) List of awards and nominations Award Date of ceremony Recipient ( s ) Result Ref ( s ) AARP Annual Movies for Grownups Awards February 6 ,
2017 Best Movie for Grownups who Refuse to Grow Up Sing Nominated Annie Awards February 4 , 2017 Outstanding Achievement , Music in an Animated Feature
Production Joby Talbot Golden Globe Awards January 8 , 2017 Best Animated Feature Film Sing Best Original Song `` Faith '' -- Ryan Tedder , Stevie Wonder and
Francis Farewell Starlite Hollywood Music in Media Awards November 17 , 2016 Best Song -- Animated Film Best Soundtrack Album Sing : Original Motion Picture
Soundtrack Outstanding Music Supervision -- Film Jojo Villanueva Won Nickelodeon Kids ' Choice Awards March 11 , 2017 Favorite Animated Movie Sing Nominated
Favorite Voice From an Animated Movie Reese Witherspoon Most Wanted Pet Favorite Soundtrack Sing Saturn Awards June 28 , 2017 Best Animated Film Nominated
Sequel ( edit ) Universal and Illumination have announced plans for a sequel , tentatively titled Sing 2 , slated for December 25 , 2020 .
</item 9>

<item 10>
Sing (2016 American film)
The animation was created entirely in France by Illumination MacGuff . Soundtrack ( edit ) Main article : Sing : Original Motion Picture Soundtrack A soundtrack
album for the film was released on December 21 , 2016 . Release ( edit ) The almost complete film was screened as a work in progress beginning September 11 ,
2016 at the Toronto International Film Festival . Universal Studios released the film on December 21 , 2016 . Home Media ( edit ) Sing was released on Blu - ray
, Blu - ray 3D , Ultra HD Blu - ray and DVD on March 21 , 2017 . It includes three short films : Gunter Babysits , Love at First Sight , and Eddie 's Life Coach
. In Gunter Babysits , Gunter offers to watch over Rosita and Norman 's piglets while they are away as he works to prove himself to be a good babysitter . In
Love at First Sight , Johnny sets Miss Crawly up with an online dating website where she manages to score a date with a lizard named Herman .
</item 10>

<item 11>
Most excerpts cover *Sing* (2016), Illumination and Universal’s animated musical directed by Garth Jennings. Koala theater owner Buster Moon (Matthew
McConaughey) stages a singing contest to save his theater; contestants including Rosita, Mike, Johnny, Ash, and Meena overcome setbacks and impress Nana
Noodleman, who helps rebuild it. Featuring over 60 songs and “Faith,” the film grossed $634.1 million, received mixed-to-positive reviews and
</item 11>

<item 12>
Sing (2016 American film)
USA Today . Retrieved November 11 , 2015 . ^ Jump up to : Hopewell , John ( June 17 , 2015 ) . `` Annecy : Chris Meledandri on Matthew McConaughey as a Koala
Legit Theater Owner , ' The Grinch ' '' . Variety . Retrieved August 3 , 2015 . ^ Jump up to : Trumbore , Dave ( November 11 , 2015 ) . `` Meet the Animated
Animals of Illumination Entertainment 's 2016 Musical Comedy , ' Sing ' '' . Collider . Retrieved November 12 , 2015 . Jump up ^ Buxton , Adam ( April 14 , 2016
) . `` EP. 16 - Pub Walk With Garth Jennings '' . soundcloud.com . Retrieved April 17 , 2016 . Jump up ^ Yuen , Jenny ( September 11 , 2016 ) . `` TIFF 2016 :
Matthew McConaughey optimistic about ' Sing ' '' . Toronto Sun . Retrieved September 12 , 2016 .
</item 12>

<item 13>
Sing (2016 American film)
Production ( edit ) In January 2014 , it was announced that Garth Jennings would write and direct an animated comedy film for Universal Pictures and
Illumination Entertainment , about `` courage , competition and carrying a tune , '' which was originally titled Lunch , and then retitled as Sing . On January
14 , 2015 , Matthew McConaughey was cast in the film 's lead voice role . Chris Meledandri and Janet Healy produced the film . On June 17 , 2015 , it was
confirmed that McConaughey 's character is named Buster and that John C. Reilly would voice Eddie , a sheep and Buster 's best friend . In November 2015 , it
was announced that Reese Witherspoon , Seth MacFarlane , Scarlett Johansson , Tori Kelly and Taron Egerton had joined the cast of the film . The film features
65 pop songs , the rights to which cost 15 percent of the film 's $75 million budget . The animation was created entirely in France by Illumination MacGuff .
</item 13>

<item 14>
*Sing* (2016) is an American 3D computer-animated musical comedy from Illumination Entertainment and Universal Pictures, directed by Garth Jennings. Featuring
anthropomorphic animals and a competition set in a theatre, it is a jukebox musical and children’s animated film. It was released in 2016, alongside other
Illumination films such as *The Secret Life of Pets*.
</item 14>

<item 15>
Sing (2016 American film)
It was directed and written by Garth Jennings , co-directed by Christophe Lourdelet and starring the voices of Matthew McConaughey , Reese Witherspoon , Seth
MacFarlane , Scarlett Johansson , John C. Reilly , Taron Egerton , and Tori Kelly . The film is about a group of anthropomorphic animals that enter a singing
competition , hosted by a koala hoping to save his theater . The film includes more than 60 songs from famous artists and also has an original song by Stevie
Wonder and Ariana Grande called `` Faith , '' which was nominated for a Golden Globe . It screened on the Toronto International Film Festival on September 11 ,
2016 , premiered at Microsoft Theater on December 3 , 2016 and was released in the United States on December 21 , 2016 , by Universal Pictures . The film
received generally positive reviews and grossed $634 million worldwide . Along with The Secret Life of Pets , it marked the first time that Illumination
Entertainment released two feature films in the same year . A sequel , entitled Sing 2 , has been announced for a release on December 25 , 2020 .
</item 15>

<item 16>
*Sing* is a 2016 American animated musical comedy-drama written and directed by Garth Jennings and produced by Illumination. A koala theater owner, Buster Moon
(Matthew McConaughey), stages a singing contest to save his theater, attracting a group of animal performers. The film features more than 60 songs and the
Golden Globe-nominated original song “Faith” by Stevie Wonder and Ariana Grande. Released by Universal on December 21, it earned $634.
</item 16>

<item 17>
Sing (2016 American film)
References ( edit ) ^ Jump up to : Felperin , Leslie ( September 11 , 2016 ) . `` ' Sing ' : Film Review '' . The Hollywood Reporter . Retrieved September 12 ,
2016 . ^ Jump up to : `` Sing ( 2016 ) '' . Box Office Mojo . Retrieved July 10 , 2017 . ^ Jump up to : Kit , Borys ( January 14 , 2015 ) . `` Matthew
McConaughey to Star in Illumination Animated Film ( Exclusive ) '' . The Hollywood Reporter . Retrieved August 3 , 2015 . Jump up ^ Amidi , Amid ( September 9 ,
2016 ) . `` A Complete List of Every Song in Illumination 's ' Sing ' '' . Cartoon Brew . Retrieved December 28 , 2016 . ^ Jump up to : Truitt , Brian (
November 10 , 2015 ) . `` Sneak peek : A-list animals ' SING ' together '' . USA Today . Retrieved November 11 , 2015 .
</item 17>

<item 18>
*Sing* (2016) received several award nominations, including an Annie Award for music, Golden Globe nominations for animated feature and original song (“Faith”),
and nominations from AARP, Nickelodeon’s Kids’ Choice Awards, and the Saturn Awards. At the 2016 Hollywood Music in Media Awards, music supervisor Jojo
Villanueva won in the film category. Universal and Illumination announced a sequel, *Sing 2*, then slated for release on December 25, 202
</item 18>

<item 19>
The references document *Sing* (2016), Illumination’s animated musical comedy starring Matthew McConaughey. They cover its development, cast and voice cameos,
soundtrack, director Garth Jennings’s work, Toronto International Film Festival promotion, box-office performance, and reviews. Sources include *The Hollywood
Reporter*, *Variety*, *USA Today*, *Collider*, *Deadline*, and *Los Angeles Times*.
</item 19>

<item 20>
Sing (2016 American film)
Sing ( 2016 American film ) - wikipedia Sing ( 2016 American film ) Jump to : navigation , search Sing Theatrical release poster Directed by Garth Jennings
Produced by Chris Meledandri Janet Healy Written by Garth Jennings Starring Matthew McConaughey Reese Witherspoon Seth MacFarlane Scarlett Johansson John C.
Reilly Taron Egerton Tori Kelly Music by Joby Talbot Edited by Gregory Perler Production company Illumination Entertainment Distributed by Universal Pictures
Release date September 11 , 2016 ( 2016 - 09 - 11 ) ( TIFF ) December 21 , 2016 ( 2016 - 12 - 21 ) ( United States ) Running time 108 minutes Country United
States Language English Budget $75 million Box office $634.1 million Sing is a 2016 American computer - animated musical comedy - drama film produced by
Illumination Entertainment .
</item 20>
=== END ITEM id=dd9734546bf93221 ===

=== ITEM id=5d7a0527c2b5474c ===
Gold sentences and facts:
Sentence 0: Janet Williams is an American soprano who has won international critical acclaim for performances at the Metropolitan Opera, Berlin Staatsoper, Paris Opera, Théâtre des Champs-Élysées, Opera de Lyon, Nice Opera, Théâtre Royal de la Monnaie, Opera Geneva, Frankfurt Opera, Cologne Opera, Leipzig Opera, San Francisco Opera, Washington Opera, Dallas Opera, and Michigan Opera Theatre as well as in concerts throughout Europe, North America, Canada, Israel and Japan with conductors including Vladimir Ashkenazy, Daniel Barenboim, Myung-whun Chung, Philippe Herreweghe, René Jacobs, Marek Janowski, Neeme Järvi, Raymond Leppard, Fabio Luisi, Sir Neville Marriner, Nicholas McGegan, Zubin Mehta, Kent Nagano, John Nelson, Donald Runnicles, Gerard Schwarz and Michael Tilson Thomas.
  Fact 0.0: Janet Williams is an American soprano.
  Fact 0.1: Janet Williams has won international critical acclaim for performances at the Metropolitan Opera, Berlin Staatsoper, Paris Opera, Theatre des Champs-Elysees, Opera de Lyon, Nice Opera, Theatre Royal de la Monnaie, Opera Geneva, Frankfurt Opera, Cologne Opera, Leipzig Opera, San Francisco Opera, Washington Opera, Dallas Opera, and Michigan Opera Theatre.
  Fact 0.2: Janet Williams has performed in concerts throughout Europe, North America, Canada, Israel and Japan.
  Fact 0.3: Janet Williams has performed with conductors including Vladimir Ashkenazy, Daniel Barenboim, Myung-whun Chung, Philippe Herreweghe, Rene Jacobs, Marek Janowski, Neeme Jarvi, Raymond Leppard, Fabio Luisi, Sir Neville Marriner, Nicholas McGegan, Zubin Mehta, Kent Nagano, John Nelson, Donald Runnicles, Gerard Schwarz and Michael Tilson Thomas.
Sentence 1: Vladimir Davidovich Ashkenazy (Russian: Влади́мир Дави́дович Ашкена́зи , "Vladimir Davidovich Ashkenazi"; born 6 July 1937) is an internationally recognized solo pianist, chamber music performer, and conductor.
  Fact 1.0: Vladimir Davidovich Ashkenazy's Russian name is Vladimir Davidovich Ashkenazi.
  Fact 1.1: Vladimir Davidovich Ashkenazy was born on 6 July 1937.
  Fact 1.2: Vladimir Davidovich Ashkenazy is an internationally recognized solo pianist.
  Fact 1.3: Vladimir Davidovich Ashkenazy is an internationally recognized chamber music performer.
  Fact 1.4: Vladimir Davidovich Ashkenazy is an internationally recognized conductor.
Sentence 2:  His recordings have earned him five Grammy awards plus Iceland's Order of the Falcon.
  Fact 2.0: Vladimir Davidovich Ashkenazy's recordings have earned him five Grammy awards.
  Fact 2.1: Vladimir Davidovich Ashkenazy has received Iceland's Order of the Falcon.

Retrieved items:
<item 1>
The Impeccable Mr. Wilson
The Impeccable Mr. Wilson is an album by American jazz pianist Teddy Wilson featuring performances recorded in 1956 for the Norgran label.
</item 1>

<item 2>
Jack Johnson (album)
Jack Johnson, later reissued as A Tribute to Jack Johnson, is a 1971 studio album and soundtrack by American jazz trumpeter, composer, and bandleader Miles
Davis.

 In 1970, Davis was asked by Bill Cayton to record music for his documentary of the same name on the life of boxer Jack Johnson.

 Johnson's saga resonated personally with Davis, who wrote in the album's liner notes of Johnson's mastery as a boxer, his affinity for fast cars, jazz,
clothes, and beautiful women, his unreconstructed blackness, and his threatening image to white men.

 This was the second film score he had composed, after "Ascenseur pour l'échafaud" in 1957.
</item 2>

<item 3>
The collection surveys music albums, artists, songs, and genres across rock, pop, metal, and electronic music. Highlights include Patty Griffin’s 2004 album
*Impossible Dream*; Edward Sharpe and the Magnetic Zeros’ 2013 album and 2010 single; the White Stripes’ rise, breakup, acclaimed *Elephant* (2003), and
Grammy-winning “Seven Nation Army”; and biographies of Meg White and Jack White. Other entries cover releases by Steve Winwood
</item 3>

<item 4>
Vladimir Ashkenazy
Vladimir Davidovich Ashkenazy (Russian: Влади́мир Дави́дович Ашкена́зи , "Vladimir Davidovich Ashkenazi"; born 6 July 1937) is an internationally recognized
solo pianist, chamber music performer, and conductor.

 He is originally from Russia and has held Icelandic citizenship since 1972.

 He has lived in Switzerland since 1978.

 Ashkenazy has collaborated with well-known orchestras and soloists.

 In addition, he has recorded a large storehouse of classical and romantic works.

 His recordings have earned him five Grammy awards plus Iceland's Order of the Falcon.
</item 4>

<item 5>
The entries cover diverse music milestones: Marc Ribot’s 2005 Albert Ayler tribute, *Spiritual Unity*; comic duo Collins & Harlan, whose 1916 recording helped
introduce “jas,” precursor to “jazz”; and reggae singer Cedric Myton, a Royal Rasses and Congos member whose voice features on *Humanity* and *Heart of the
Congos*. They also describe early Dean Martin, Chico Hamilton, Shelly Manne, and Maynard
</item 5>

<item 6>
Grammy Award for Best Male Rap Solo Performance
The Grammy Award for Best Male Rap Solo Performance was an honor presented to male recording artists at the 45th Grammy Awards in 2003 and the 46th Grammy
Awards in 2004 for quality rap solo performances.

 The Grammy Awards, an annual ceremony that was established in 1958, and originally called the Gramophone Awards, are presented by the National Academy of
Recording Arts and Sciences of the United States to "honor artistic achievement, technical proficiency and overall excellence in the recording industry, without
regard to album sales or chart position".
</item 6>

<item 7>
Janet Williams (soprano)
Janet Williams is an American soprano who has won international critical acclaim for performances at the Metropolitan Opera, Berlin Staatsoper, Paris Opera,
Théâtre des Champs-Élysées, Opera de Lyon, Nice Opera, Théâtre Royal de la Monnaie, Opera Geneva, Frankfurt Opera, Cologne Opera, Leipzig Opera, San Francisco
Opera, Washington Opera, Dallas Opera, and Michigan Opera Theatre as well as in concerts throughout Europe, North America, Canada, Israel and Japan with
conductors including Vladimir Ashkenazy, Daniel Barenboim, Myung-whun Chung, Philippe Herreweghe, René Jacobs, Marek Janowski, Neeme Järvi, Raymond Leppard,
Fabio Luisi, Sir Neville Marriner, Nicholas McGegan, Zubin Mehta, Kent Nagano, John Nelson, Donald Runnicles, Gerard Schwarz and Michael Tilson Thomas.
</item 7>

<item 8>
Robert Glasper
Robert Glasper (born April 6, 1978, in Houston, Texas) is an American pianist and record producer.

 He has been nominated for 6 Grammys, has won 3 Grammy Awards and is currently nominated for an Emmy Award.

 His 2012 album "Black Radio" won the Grammy Award for Best R&B Album at the 55th Grammy Awards.

 His 2014 album "Black Radio 2" won the Grammy Award for Best Traditional R&B Performance at the 56th Grammy Awards.

 The song "These Walls" from Kendrick Lamar's album "To Pimp A Butterfly" won Best Rap/Sung Collaboration at the 57th Grammy Awards, on which Glasper plays
keys.

 The soundtrack for the film "Miles Ahead" won Best Soundtrack Compilation at the 58th Grammy Awards, for which Glasper was a producer.

 The song "Letter To The Free", written with Common, is nominated for an Emmy Award for Best Original Song in the Ava Duvernay documentary film "13th" (Netflix)
at the 2017 Emmys.
</item 8>

<item 9>
Two Horizons
Two Horizons is the fifth solo album by Irish singer Moya Brennan.

 It is her first full-length release under the name "Moya Brennan", as opposed to "Máire Brennan".

 The album was predominantly recorded in her home studio in Dublin and was nominated for a Grammy award.

 The album was recorded between 2002–2003 and first became available on 23 October 2003.

 It is also Brennan's first non-Christian album since her 1993 recording Misty Eyed Adventures.

 It is the most successful of her solo albums to date and the second to be Grammy-nominated.
</item 9>

<item 10>
The selections survey music history across patriotic songs and anthem protests; reggae, country, jazz, rock, pop, R&B, and electronic music; and radio programs,
awards, and chart milestones. They profile artists including Cedric Myton, Florence Welch, Steve Winwood, and George Thorogood, and highlight releases by IU,
S.H.E, BT, Icehouse, and others. Notable achievements include Grammy and award wins, platinum and multi-million sales, chart-topping singles,
</item 10>

<item 11>
David M. Arden
David M. Arden (born September 6, 1949) is an American concert pianist whose performing and recording career has focused predominantly on contemporary and
American classical repertoire, including premiere performances and first recordings of piano works by a number of notable contemporary composers, such as Henryk
Górecki, Luciano Berio, Earle Brown, Carson Kievman and David Lang.

 The Russian composer Galina Ustvolskaya named Arden's recording of her 12 Preludes for Piano as her preferred recording of that work.
</item 11>

<item 12>
Marvin Hamlisch
Marvin Frederick Hamlisch (June 2, 1944August 6, 2012) was an American composer and conductor.

 Hamlisch was one of only twelve people to win Emmy, Grammy, Oscar and Tony awards.

 This collection of all four is referred to as an "EGOT".

 He is one of only two people (along with Richard Rodgers) to have won those four prizes and a Pulitzer Prize.
</item 12>

<item 13>
Fred Hersch
Fred Hersch (born October 21, 1955) is an American jazz pianist and educator.

 He has performed solo and led his own groups, including the Pocket Orchestra consisting of piano, trumpet, voice, and percussion.

 He was the first person to play weeklong engagements as a solo pianist at the Village Vanguard in New York City.

 He has recorded more than 70 of his jazz compositions.

 Hersch has been nominated for several Grammy Awards, and, as of December 2014, had been on the Jazz Studies faculty of the New England Conservatory since 1980
(with breaks).
</item 13>

<item 14>
Chico Hamilton Trio
Chico Hamilton Trio is an album by drummer and bandleader Chico Hamilton recorded at sessions in 1953, 1954 and 1956 released on the Pacific Jazz label.

 The album features Hamilton's first recordings for Pacific Jazz from 1953 and 1954, six tracks originally released on a 10-inch album, along with an additional
four recordings from 1956.
</item 14>

<item 15>
Profiles span musicians across jazz, rock, metal, electronic, gospel, and pop. Robert Glasper has three Grammys; Carlos Santana, ten Grammys and a landmark
Latin-rock fusion career. Daron Malakian (System of a Down), Gaahl (Gorgoroth), Roy Khan (Kamelot), Toshi (X Japan), and Rivermaya’s former guitarist Perfecto
de Castro are noted rock figures. Relient K’s Matt Thiessen, electronic artists Greg Davis and
</item 15>

<item 16>
Robson & Jerome’s 1995 debut topped the UK chart, selling 2.04 million copies; its 42-day record for reaching two million lasted until Adele’s *25*. Forbes’
Beatles tribute won Sweden’s 1977 selection but finished last at Eurovision. Dylan’s 1978 “Baby, Stop Crying” reached UK #13. Jobim’s “Corcovado” became “Quiet
Nights of Quiet Stars”; Andy Williams and Kitty Kallen recorded it. “
</item 16>

<item 17>
Premio Lo Nuestro 2003 marked the awards’ 15th anniversary, hosted by Marco Antonio Regil and Adal Ramones. Juanes and Celia Cruz each won four awards; Pilar
Montenegro won three. Highlights included a 15-year Latin-hits medley and Fania All-Stars’ tribute to Cruz. The remaining entries cover Madonna songs and
videos; Gloria Trevi’s career and albums; Luis Miguel’s *Todos Los Romances*; chart histories and
</item 17>

<item 18>
Don Williams discography
This is a detailed discography for American country music artist Don Williams.
</item 18>

<item 19>
Elton John
Sir Elton Hercules John, (born Reginald Kenneth Dwight; 25 March 1947), is an English singer, pianist, and composer.

 He has worked with lyricist Bernie Taupin as his songwriting partner since 1967; they have collaborated on more than 30 albums to date.

 In his five-decade career Elton John has sold more than 300million records, making him one of the best-selling music artists in the world.

 He has more than fifty Top 40 hits, including seven consecutive No. 1 US albums, 58 "Billboard" Top 40 singles, 27 Top 10, four No. 2 and nine No. 1.

 For 31 consecutive years (1970–2000) he had at least one song in the "Billboard" Hot 100.

 His tribute single, re-penned in dedication to the late Princess Diana, "Candle in the Wind 1997" sold over 33million copies worldwide and is the best-selling
single in the history of the UK and US singles charts.

 He has also composed music, produced records, and has occasionally acted in films.
</item 19>

<item 20>
Refugees of the Heart
Refugees of the Heart is the sixth solo studio album by Steve Winwood, released in 1990.

 The album contained the hit single, "One and Only Man", which topped the Mainstream Rock Tracks chart and saw the return of former Traffic bandmate Jim Capaldi
to Winwood's songwriting team.

 By coincidence, a Traffic reunion followed in 1994.

 Because of that collaboration, Winwood would not record another solo album until late 1997.

 Also "I Will Be Here" and "Another Deal Goes Down" were released as singles.

 Winwood stated about the closing track, “In The Light Of Day”: 'When Will and I wrote the song (.

.)

 it was our idea of what Nelson Mandela's dream was, while he was in prison.

 It was really just a fantasy of ours, but that’s what we based the song on.'
</item 20>
=== END ITEM id=5d7a0527c2b5474c ===
