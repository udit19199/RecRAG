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

This file has 1 items.

=== ITEM id=5eb2494fb762cefb ===
Gold sentences and facts:
Sentence 0: Physics of the Future: How Science Will Shape Human Destiny and Our Daily Lives by the Year 2100 is a 2011 book by theoretical physicist Michio Kaku, author of "Hyperspace" and "Physics of the Impossible". In it Kaku speculates about possible future technological development over the next 100 years. He interviews notable scientists about their fields of research and lays out his vision of coming developments in medicine, computing, artificial intelligence, nanotechnology, and energy production. The book was on the New York Times Bestseller List for five weeks.
  Fact 0.0: Physics of the Future: How Science Will Shape Human Destiny and Our Daily Lives by the Year 2100 is a 2011 book.
  Fact 0.1: Physics of the Future is by theoretical physicist Michio Kaku.
  Fact 0.2: Michio Kaku is the author of 'Hyperspace'.
  Fact 0.3: Michio Kaku is the author of 'Physics of the Impossible'.
  Fact 0.4: In Physics of the Future, Michio Kaku speculates about possible future technological development over the next 100 years.
  Fact 0.5: In Physics of the Future, Michio Kaku interviews notable scientists about their fields of research.
  Fact 0.6: In Physics of the Future, Michio Kaku lays out his vision of coming developments in medicine, computing, artificial intelligence, nanotechnology, and energy production.
  Fact 0.7: Physics of the Future was on the New York Times Bestseller List for five weeks.
Sentence 1: Parallel Worlds: A Journey Through Creation, Higher Dimensions, and the Future of the Cosmos is a popular science book by Michio Kaku first published in 2004.
  Fact 1.0: Parallel Worlds: A Journey Through Creation, Higher Dimensions, and the Future of the Cosmos is a popular science book by Michio Kaku.
  Fact 1.1: Parallel Worlds was first published in 2004.

Retrieved items:
<item 1>
Darko Suvin
He is best known for several major works of criticism and literary history devoted to science fiction. He was editor of "Science-Fiction Studies" (later
respelled as "Science Fiction Studies") from 1973 to 1980. After his retirement from McGill in 1999, he has lived in Lucca, Italy. He is a Fellow of the Royal
Society of Canada (Academy of Humanities and Social Sciences).
</item 1>

<item 2>
The World (archipelago)
The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a
world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from
Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was
originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist
companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
</item 2>

<item 3>
Alfred North Whitehead
To put it another way, a thing or person is often seen as having a "defining essence" or a "core identity" that is unchanging, and describes what the thing or
person really is. In this way of thinking, things and people are seen as fundamentally the same through time, with any changes being qualitative and secondary
to their core identity (e.g. "Mark's hair has turned gray as he has gotten older, but he is still the same person"). But in Whitehead's cosmology, the only
fundamentally existent things are discrete "occasions of experience" that overlap one another in time and space, and jointly make up the enduring person or
thing. On the other hand, what ordinary thinking often regards as "the essence of a thing" or "the identity/core of a person" is an abstract generalization of
what is regarded as that person or thing's most important or salient features across time. Identities do not define people, people define identities. Everything
changes from moment to moment, and to think of anything as having an "enduring essence" misses the fact that "all things flow", though it is often a useful way
of speaking.
</item 3>

<item 4>
H.I.V.E. (series)
Higher Institute of Villainous Education (2006) The Overlord Protocol (2007) Escape Velocity (2008) Interception Point / Spook's Tale (2009) (World Book day
Special, only 60 pages long and accompanied with other book) Dreadnought (2009) Rogue (2010) Zero Hour (2012) Aftershock (2014) Deadlock (2015)
</item 4>

<item 5>
The Shadow of Saganami
The Shadow of Saganami is a science fiction novel by American writer David Weber, published in 2004. Set in the Honorverse, it has been billed as the first in
the "Saganami Island" series, spun off from the main Honor Harrington series. The book debuted at #16 on "The New York Times" best seller list for hardcover
fiction.
</item 5>

<item 6>
Simon Blackburn
He retired as the professor of philosophy at the University of Cambridge in 2011, but remains a distinguished research professor of philosophy at the University
of North Carolina at Chapel Hill, teaching every fall semester. He is also a Fellow of Trinity College, Cambridge, and a member of the professoriate of New
College of the Humanities. He was previously a Fellow of Pembroke College, Oxford and has also taught full-time at the University of North Carolina as an Edna
J. Koury Professor. He is a former president of the Aristotelian Society, having served the 2009–2010 term. He was elected a Fellow of the British Academy in
2002 and a Foreign Honorary Fellow of the American Academy of Arts & Sciences in 2008.
</item 6>

<item 7>
David Markson
David Merrill Markson (December 20, 1927 – c. June 4, 2010) was an American novelist. He was the author of several postmodern novels, including "Springer's
Progress", "Wittgenstein's Mistress", and "Reader's Block". His final book, "The Last Novel", published in 2007, was called "a real tour de force" by "The New
York Times".
</item 7>

<item 8>
Vasant Dhar
Vasant Dhar is a professor at the Stern School of Business and the Center for Data Science at New York University, former Editor-in-Chief of the journal "Big
Data." and the founder of SCT Capital, one of the first machine-learning-based hedge funds in New York City in the 90s.
</item 8>

<item 9>
Roberto Andorno
Roberto Andorno is Associate Professor at the Faculty of Law, University of Zurich (Switzerland). He is also Research Fellow at the University's Institute of
Biomedical Ethics and Medical History. Originally from Argentina, he holds doctoral degrees in law from the Universities of Buenos Aires (1991) and Paris XII
(1994), both on topics related to the ethical and legal aspects of assisted reproductive technologies. Between 1999 and 2005 he conducted various research
projects relating to global bioethics, human dignity, and human rights at the Laval University (Quebec, Canada), and at the Universities of Göttingen and
Tübingen, in Germany.
</item 9>

<item 10>
Frances E. Allen
Frances Elizabeth "Fran" Allen (born August 4, 1932) is an American computer scientist and pioneer in the field of optimizing compilers. Allen was the first
female IBM Fellow and in 2006 became the first woman to win the Turing Award. Her achievements include seminal work in compilers, program optimization, and
parallelization. Since 2002, she has been a Fellow Emerita from IBM.
</item 10>

<item 11>
Roy MacSkimming
Born in Ottawa, Ontario and educated at the University of Toronto, MacSkimming broke into book publishing in 1964 at Clarke, Irwin and later co-founded New
Press, one of Canada's leading small presses of the 1970s. He has been books editor and literary columnist at "The Toronto Star", and has contributed to a
number of newspapers and periodicals, including "The Globe and Mail", "The Ottawa Citizen", "Maclean's" and "Saturday Night". MacSkimming has served as
publishing officer with the Canada Council for the Arts, and policy director of the Association of Canadian Publishers.
</item 11>

<item 12>
Philip Hallie
Philip Paul Hallie (1922–1994) was an author, philosopher and professor at Wesleyan University for 32 years. During World War II he served in the US Army. His
degrees were from Harvard, Oxford (where he was a Rhodes Scholar at Jesus College from 1949 to 1951) and Grinnell College.
</item 12>

<item 13>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 13>

<item 14>
Andrew Szanton
A 1985 graduate of Princeton University, Andrew Szanton worked for several years as an oral historian for the Smithsonian Institution before becoming an author.
It was through the Smithsonian that Szanton first encountered the Hungarian-American Eugene Wigner, a famously modest man who had always resisted entreaties to
write his memoirs. Reminded of his own mortality by the raft of old friends and colleagues dying, Dr. Wigner agreed to write his memoir, with Szanton assisting.
The result was "The Recollections of Eugene P. Wigner".
</item 14>

<item 15>
Erewhon Revisited
Erewhon Revisited Twenty Years Later, Both by the Original Discoverer of the Country and by His Son (1901) is a satirical novel by Samuel Butler, forming a
belated sequel to his "Erewhon" (1872). "The Cambridge History of English and American Literature" judges that it "has less of the free imaginative play of its
predecessor…but, in sharp brilliance of wit and criticism, in intellectual unity and coherence, it surpasses "Erewhon"".
</item 15>

<item 16>
Timothy Gallwey
W. Timothy Gallwey (born 1938 in San Francisco) is an author who has written a series of books in which he has set forth a new methodology for coaching and for
the development of personal and professional excellence in a variety of fields that he calls "the Inner Game". Since he began writing in the 1970s, his books
include "The Inner Game of Tennis", "The Inner Game of Golf", "The Inner Game of Music" (with Barry Green), "Inner Skiing" and "The Inner Game of Work".
Gallwey's seminal work is "The Inner Game of Tennis", with more than one million copies in print. Besides sports, his training methods have been applied to the
fields of business, health, and education.
</item 16>

<item 17>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 17>

<item 18>
Aurel Braun
Aurel Braun is Professor of International Relations and Political Science at the University of Toronto. He is also a senior member of the Centre for Eurasian,
Russian and East European Studies and of the Centre for International Studies, and a Fellow and Senator of Trinity College at the University of Toronto. Braun
has twice been appointed a Visiting Scholar at the Hoover Institution, Stanford University. Braun received his Ph.D. in international relations from the London
School of Economics (London, England). He is a Canadian citizen.
</item 18>

<item 19>
Winning Colors (novel)
Winning Colors is the third novel in the space opera, military science fiction Familias Regnant fictional universe written by Elizabeth Moon; it continues the
plot centered on the adventures of captain Heris Serrano and the maturation of several wealthy Families' scions, which was begun in "Hunting Party" and
continued in "Sporting Chance".
</item 19>

<item 20>
Robert Walmsley
Robert Walmsley was born in Aberdeen, Scotland, on 1 February 1941 and was educated at Fettes College in Edinburgh. He joined the Royal Navy as a Dartmouth
Cadet in 1958, and went on to read Mechanical Sciences at Queens' College, Cambridge, before taking up a range of seagoing appointments, mainly in submarines,
developing an expertise in nuclear propulsion. During his naval career he was at times Chairman of the Naval Nuclear Technical Safety Panel and Director
General, Submarines. For three years, he was the Assistant Chief of the Defence Staff for Communications, Command, Control and Information Systems. His final
naval appointment (in 1994) was as Controller of the Navy and member of the Navy Board as a vice admiral. He was appointed a Knight Commander of the Order of
the Bath in 1995.
</item 20>

<item 21>
Duncan Tucker
Tucker was born in Arizona and graduated from New York University. After the short subject film "The Mountain King", which was screened at over 31 international
festivals, he wrote and directed his first feature film, "Transamerica". His book "Many Fish" is published by Ascent, and his photos and pictures are exhibited
at many New York art galleries.
</item 21>

<item 22>
Jean-François Miniac
Jean-François Miniac (born 1967), better known under his pen name Solidor, is a French comic book creator (writer and artist). He was born in Paris born,
February 17, 1967, and lives in France.
</item 22>

<item 23>
Idealism
J. M. E. McTaggart of Cambridge University, argued that minds alone exist and only relate to each other through love. Space, time and material objects are
unreal. In The Unreality of Time he argued that time is an illusion because it is impossible to produce a coherent account of a sequence of events. The Nature
of Existence (1927) contained his arguments that space, time, and matter cannot possibly be real. In his Studies in Hegelian Cosmology (Cambridge, 1901, p196)
he declared that metaphysics are not relevant to social and political action. McTaggart "thought that Hegel was wrong in supposing that metaphysics could show
that the state is more than a means to the good of the individuals who compose it". For McTaggart "philosophy can give us very little, if any, guidance in
action... Why should a Hegelian citizen be surprised that his belief as to the organic nature of the Absolute does not help him in deciding how to vote? Would a
Hegelian engineer be reasonable in expecting that his belief that all matter is spirit should help him in planning a bridge?
</item 23>

<item 24>
William Alfred
William Alfred (August 16, 1922 – May 20, 1999) was a playwright and Professor of English literature at Harvard University. He was born in Brooklyn, New York,
and served in the Army tank corps and quartermaster's corps in World War II. He received a B.A. from Brooklyn College in 1948, and received an M.A. in English
from Harvard in 1949. He earned his Ph.D. at Harvard in 1954. He began teaching at Harvard that same year and was appointed full professor in 1963, and in 1980
named Abbott Lawrence Lowell Professor of the Humanities. He retired in 1991.
</item 24>

<item 25>
Myron Orfield
Myron Orfield (born July 27, 1961) is an American law professor at the University of Minnesota, director of its Institute on Metropolitan Opportunity, and a
former non-resident senior fellow at the Brookings Institution. He has been called "the most influential social demographer in America's burgeoning regional
movement." Orfield teaches and writes in the fields of civil rights, state and local government, state and local finance, land use, questions of regional
governance, and the legislative process. He is known for developing a classification scheme for U.S. suburbs (based on stage of development, social stress and
fiscal capacity), documenting suburban racial change and resegregation, and for developing innovative regional land use, public finance, and governmental
reforms. He is a former member of the Minnesota Legislature, having served in both the state house (1991-2001) and senate (2001-2003) and is the younger brother
of Gary Orfield, a political scientist at UCLA.
</item 25>

<item 26>
Tom Swift in the City of Gold
Tom Swift in the City of Gold, or, or, Marvelous Adventures Underground, is Volume 11 in the original Tom Swift novel series published by Grosset & Dunlap.
</item 26>

<item 27>
Jesse Alexander
Jesse Alexander is an American television writer and producer. He was a co-executive producer and writer on "Heroes". Originally from Santa Barbara, California,
Alexander attended Sarah Lawrence College and AFI Conservatory. At Sarah Lawrence, he befriended J. J. Abrams, his collaborator on a number of projects.
</item 27>

<item 28>
Bruce Chadwick
Bruce Chadwick spent 23 years as a journalist with the New York Daily News before earning a doctorate in American history in 1994 at Rutgers University, where
he now teaches part-time. Bruce Chadwick is also known as the world’s greatest professor.
</item 28>

<item 29>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 29>

<item 30>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 30>

<item 31>
Abraham Lavender
Abraham D. Lavender (born 1940) is a professor of Sociology at Florida International University in Miami, Florida, where his special areas of interest include
ethnic relations, Judaica, political sociology, urban sociology, the sociology of sexuality, and social deviance. He is Editor in Chief of the 'Journal of
Spanish, Portuguese, and Italian Crypto Jews', and is past president of the Society for Crypto-Judaic Studies. He has previously been a professor of sociology
at St. Mary's College in Maryland, and at the University of Miami. He has taught at FIU since 1990.
</item 31>

<item 32>
William J. Ripple
William J. Ripple is a Distinguished Professor of Ecology at Oregon State University in the Department of Forest Ecosystems and Society. He is a widely
published researcher and a prominent figure in the field of ecology. He is best known for his research on terrestrial trophic cascades, particularly the role of
the gray wolf ("Canis lupus") in North America as an apex predator and a keystone species that shapes food webs and landscape structures via “top-down”
pressures.
</item 32>

<item 33>
Physics of the Future
Physics of the Future: How Science Will Shape Human Destiny and Our Daily Lives by the Year 2100 is a 2011 book by theoretical physicist Michio Kaku, author of
"Hyperspace" and "Physics of the Impossible". In it Kaku speculates about possible future technological development over the next 100 years. He interviews
notable scientists about their fields of research and lays out his vision of coming developments in medicine, computing, artificial intelligence,
nanotechnology, and energy production. The book was on the New York Times Bestseller List for five weeks.
</item 33>

<item 34>
Linda Rampell
Linda Rampell, born 5 December 1971, in Stockholm, Sweden, is a Swedish design theorist, critic, lecturer and author. She holds a Ph.D. at Lund University. In
her Ph.D. thesis she deconstructs the modernist discourse of nationalist design in Sweden. In her postdoctoral research project "Homo Capitalistes", she
concludes that ”the only ism after postmodernism is consumerism”, and that the postmodern condition has become a "shopmodern condition", in which aesthetics and
economics have merged into "aesthetonomics", which defines an economy of seeing evaluating how much a being is worth. Rampell is a member of International
Association of Art Critics (AICA) and has written articles, essays and books on the subject design theory.
</item 34>

<item 35>
The Path (TV series)
Eddie Lane lives in Upstate New York with his wife Sarah and their two children, Hawk and Summer. They are all members of the Meyerist Movement, which combines
aspects of New Age philosophy, shamanism, Scientology, Christian mysticism and Utopianism with a few elements from the Shakers, Sufism, Tibetan Buddhism and
Freemasonry ritual. Eddie returns from Peru, where he had undergone a spiritual retreat designed to advance him further up Meyerism's spiritual ladder.
Unbeknownst to his family, while in Peru, Eddie experienced a revelation which causes him to question his faith in Meyerism. Meanwhile, Cal Roberts, a friend of
Sarah's and one of Meyerism's top leaders, is looking to expand their influence and deal with the imminent death of their founder, Doctor Stephen Meyer.
</item 35>

<item 36>
Kim Vicente
Kim Vicente is an inactive professor of Mechanical and Industrial Engineering at the University of Toronto. He was previously a researcher, teacher, and author
in the field of human factors. He is best known for his two books: "" and "Cognitive Work Analysis".
</item 36>

<item 37>
2030 (novel)
2030: The Real Story of What Happens to America is the first novel by American actor and comedian Albert Brooks.
</item 37>

<item 38>
Joe Buff
Joe Buff is an American author of naval techno-thrillers, including the bestseller "Tidal Rip". Before becoming a full-time writer in 1997, he was an actuary
for 20 years.
</item 38>

<item 39>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 39>

<item 40>
Harold Homer Anderson
Harold Homer Anderson (October 23, 1897 – February 9, 1990) was an American research professor of psychology at Michigan State University, who published on
child psychology, clinical psychology, personality, and cross-national research.
</item 40>

<item 41>
Karl Popper
In 2004, philosopher and psychologist Michel ter Hark (Groningen, The Netherlands) published a book, called Popper, Otto Selz and the rise of evolutionary
epistemology, in which he claimed that Popper took some of his ideas from his tutor, the German psychologist Otto Selz. Selz never published his ideas, partly
because of the rise of Nazism, which forced him to quit his work in 1933, and the prohibition of referring to Selz' work. Popper, the historian of ideas and his
scholarship, is criticised in some academic quarters for his rejection of Plato, Hegel and Marx.
</item 41>

<item 42>
Marc H. Ellis
Marc H. Ellis (born 1952) is an American author, liberation theologian, and a retired University Professor of Jewish Studies, Professor of History and Director
of the Center for Jewish Studies at Baylor University. He is currently visiting professor of several international universities, including the University of
Innsbruck, Austria and the United Nations University for Peace, Costa Rica.
</item 42>

<item 43>
David Belbin
He was born in Sheffield, Yorkshire and has lived in Nottingham since attending the University of Nottingham where he earned a degree in English Literature and
American Studies. After university, he taught English and Media Studies in Nottingham before becoming a full-time writer in 1994. Since 2002, he has worked
part-time at Nottingham Trent University, where he teaches Creative Writing.
</item 43>

<item 44>
The Goblin Emperor
The Goblin Emperor is a 2014 fantasy novel written by the American author Sarah Monette under the pseudonym Katherine Addison. The novel received the Locus
Award for Best Fantasy Novel and was nominated for the Nebula, Hugo and World Fantasy Awards. It was well received by critics, who noted the strength of the
protagonist's characterization and, unusual for fantasy, the work's warm and understated tone.
</item 44>

<item 45>
Guy Williams (actor)
Guy Williams played Professor John Robinson, expert in astrophysics and geology, who commanded the mission of the Jupiter 2 spaceship, taking his family in a
voyage to colonize the Alpha Centauri star system.
</item 45>

<item 46>
Gemini Division
Gemini Division is an American science fiction series of five- to seven-minute long episodes created by Electric Farm Entertainment which went into production
in March 2008. Based on an original story by Brent Friedman the online series was developed by Joshua Stern. The show currently airs on NBC.com as part of their
online content lineup. The series began August 18, 2008. The series stars Rosario Dawson, who worked with Electric Farm Entertainment on the Webby nominated
cult internet series "Afterworld". J Alex Reed and Duane Loose will be showrunners, while Brent Friedman and Stan Rowgow serve as executive producers. The
writing staff includes Brent Friedman, Andy Black, Lawrence Frank, and Jacqui Zambrano. Stan Rogow is also credited as Director and is presumed to direct a
number of the episodes with the rest being directed by Neal Israel. Web content development is being managed by producers Ben Raab and Deric Hugues web content
producers.
</item 46>

<item 47>
Julian Marshall (journalist)
Julian Marshall is a British journalist and radio broadcaster working for the BBC. Marshall is one of the main presenters of "Newshour" on the BBC World
Service.
</item 47>

<item 48>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 48>

<item 49>
The Land of Stories
The Land of Stories is a series of children's fiction, adventure and fantasy books written by American author, actor and singer Chris Colfer. The first book,
The Wishing Spell, was released on July 17, 2012. The sixth and final book was published in July 2017. The books are described by Colfer as a ``modern day fairy
tale '', following twins Alex and Conner Bailey as they fall from the real world into a world full of fairy tales they have only ever read about before and
discover there is more to this world than meets the eye.
</item 49>

<item 50>
The Democratic Paradox
The Democratic Paradox is a collection of essays by the Belgian political theorist Chantal Mouffe, published in 2000 by Verso Books. The essays offer further
discussion of the concept of radical democracy that Mouffe explored in "Hegemony and Socialist Strategy", co-authored by Ernesto Laclau. In this collection,
Mouffe deals with the specific conflicts between the post-Marxist democratic theory that she and Laclau theorized in "Hegemony and Socialist Strategy" and the
competing democratic theories proposed by Jürgen Habermas and John Rawls. Verso's UK blog characterizes "The Democratic Paradox" as Mouffe's most accessible
review of her perspectives on radical democracy.
</item 50>

<item 51>
The Crossovers
The Crossovers is a comic book series created in 2003 by Robert Rodi (writer), Mauricet (penciller #1-6) and Ernie Colón (inker), and published by CrossGen. The
comics are self-referential and multi-genre satire.
</item 51>

<item 52>
Journal of Theoretical Biology
The journal was established in 1961. Its founding editor-in-chief was English biologist James F. Danielli, who remained editor until his death in 1984. Other
notable founding members of the Editorial Board included Melvin Calvin, Barry Commoner, Christian De Duve, Daniel Mazia, Jacques Monod, Conrad Waddington, and
John Zachary Young. The "Journal of Theoretical Biology" is published by Elsevier and, , the editors-in-chief are Denise Kirschner (University of Michigan
Medical School), Yoh Iwasa (Kyushu University), and Lewis Wolpert (University College London). According to the "Journal Citation Reports", the journal has a
2015 impact factor of 2.049.
</item 52>

<item 53>
Deborah Estrin
Estrin has received numerous academic and popular recognitions for her research. She was named one of "Popular Science"'s "Brilliant 10" in 2003. In 2007, she
was elected a Fellow of the American Academy of Arts and Sciences, and in 2009 was inducted into the National Academy of Engineering. She is a fellow of the ACM
and the IEEE.
</item 53>

<item 54>
Neville A. Stanton
Neville A. Stanton is a British Professor of Human Factors and Ergonomics at the University of Southampton. Prof Stanton is a Chartered Engineer (C.Eng),
Chartered Psychologist (C.Psychol) and Chartered Ergonomist (C.ErgHF). He has written and edited over a forty books and over three hundered peer-reviewed
journal papers on applications of the subject. Stanton is a Fellow of the British Psychological Society, a Fellow of The Institute of Ergonomics and Human
Factors and a member of the Institution of Engineering and Technology. He has been published in academic journals including "Nature". He has also helped
organisations design new human-machine interfaces, such as the Adaptive Cruise Control system for Jaguar Cars.
</item 54>

<item 55>
Vasik Rajlich
Vasik Rajlich (born 1971 in Cleveland, Ohio) is an International Master in chess and the author of Rybka, previously one of the strongest chess playing programs
in the world. Rajlich is a dual Czechoslovakian-American citizen by birth; he was born in the United States of America to Czech parents, at that time graduate
students, but grew up in Prague. He later spent years in the United States as a student, graduating from MIT.
</item 55>

<item 56>
David Means
David Means (born October 17, 1961) is an American short story writer and novelist based in Nyack, New York. His stories have appeared in many publications,
including "Esquire", "The New Yorker", and "Harper's". They are frequently set in the Midwest or the Rust Belt, or along the Hudson River in New York.
</item 56>

<item 57>
J. David Irwin
J. David Irwin (born August 9, 1939 in Minneapolis, Minnesota) is an American engineering educator and author of popular textbooks in electrical engineering and
related areas. He is the Earle C. Williams Eminent Scholar and former Electrical and Computer Engineering Department Head at Auburn University. Irwin is one of
the longest serving Department Heads of Electrical and Computer Engineering (ECE) in the world, having been appointed to lead the (then Electrical Engineering)
Department at Auburn in 1973. He had also served as President of the ECE honor society Eta Kappa Nu; President of the US National Electrical Engineering
Department Head Association; and President of two IEEE technical societies, on Industrial Electronics and on Education.
</item 57>

<item 58>
Philippe Flajolet
A former student of École Polytechnique, Philippe Flajolet received his Ph.D. in computer science from University Paris Diderot in 1973 and state doctorate from
Paris-Sud 11 University in 1979. Most of Philippe Flajolet's research work was dedicated towards general methods for analyzing the computational complexity of
algorithms, including the theory of average-case complexity. He introduced the theory of analytic combinatorics. With Robert Sedgewick of Princeton University,
he wrote the first book-length treatment of the
</item 58>

<item 59>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 59>

<item 60>
Vladimir Veksler
Veksler's family moved from Zhitomir to Moscow in 1915. In 1931 he graduated from the Moscow Power Engineering Institute. He began working at the Lebedev
Physical Institute in 1936, and became involved in particle detector development and the study of cosmic rays. He participated in a number of expeditions to the
Pamir Mountains and to Mount Elbrus, which were devoted to the study of cosmic ray composition. In 1944, he began working in the field of accelerator physics,
where he became famous for the invention of the microtron, and the development of the synchrotron in independence to Edwin McMillan, pursuing the development of
modern particle accelerators.
</item 60>

<item 61>
Mark Schultz (comics)
Mark Schultz (; born June 7, 1955) is an American writer and illustrator of books and comics. His most widely recognized work is his self-created and owned
comic book series, "Xenozoic Tales," about a post-apocalyptic world where dinosaurs and other prehistoric creatures coexist with humans. He is also the current
writer of the "Prince Valiant" comic strip.
</item 61>

<item 62>
Nimrod Hunt
Nimrod Hunt is a science fiction novel by Charles Sheffield. The story takes place hundreds of years in the future, with humanity having extensively colonized
surrounding space, including beyond the solar system. Humans have encountered three extraterrestrial races, which although all bizarrely different in physiology
and psychology coexist peacefully. In order to defend from unknown threats beyond known space, a security company creates highly advanced robotic soldiers to
patrol the border. These go haywire and become the single greatest threat. A series of four-member teams, with a representative from each species, is dispatched
to deal with the problem. The action of the story follows one such team.
</item 62>

<item 63>
Stan Allen
Stan Allen is an American architect, theorist and former dean of Princeton University School of Architecture. He received a B.A. from Brown University, a
B.Arch. from Cooper Union and an M.Arch. from Princeton University. He has worked in the offices of Richard Meier and Rafael Moneo, and was formerly the
director, with landscape architect James Corner, of Field Operations. His practice, Stan Allen Architect, is based in New York City.
</item 63>

<item 64>
Mark Starowicz
Born in Worksop, England, the son of Polish émigrés, he and his family immigrated to Montreal in 1954. He attended Loyola High School and received a B.A. from
McGill University in 1968. In 1964, he started as a reporter for the "Montreal Gazette". He moved to the "McGill Daily" in 1968 and to the "Toronto Star" in
1969.
</item 64>

<item 65>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 65>

<item 66>
A Shadow on the Glass
The series follows the characters Llian, a brilliant chronicler from the College of Histories in Chanthed, and Karan, a young woman who owns the humble lands of
Gothryme. "A Shadow on the Glass" was published in 1998 by Penguin Books.
</item 66>

<item 67>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 67>

<item 68>
Wil Wheaton
Richard William Wheaton III (born July 29, 1972) is an American actor, blogger, voice actor and writer. He portrayed Wesley Crusher on the television series
Star Trek: The Next Generation, Gordie Lachance in the film Stand by Me, Joey Trotta in Toy Soldiers and Bennett Hoenicker in Flubber. Wheaton has also appeared
in recurring roles as Aqualad in Teen Titans, Cosmic Boy on the Legion of Super Heroes and Mike Morningstar / Darkstar in the Ben 10 universe. He has also
regularly appeared as a fictionalized version of himself on the CBS sitcom The Big Bang Theory and in the roles of Fawkes on The Guild, Colin Mason on Leverage
and Dr. Isaac Parrish on Eureka. Wheaton is also the host and co-creator of the YouTube board game show TableTop.
</item 68>

<item 69>
Victor Heck
Victor Heck (born David Nordhaus, July 20, 1967 in St. Louis, Missouri) is an American editor and horror fiction author whose novels and short stories are
published under his pen name. He is the former owner/operator of DarkTales Publications. In 1999, Heck’s "The Asylum Volume 1: The Psycho Ward" was nominated
for the British Fantasy Award for Best Anthology.
</item 69>

<item 70>
Leslie Kirwan
Leslie A. Kirwan is an American government official and college administrator who currently serves as the Faculty of Arts and Sciences Dean for Administration
and Finance at Harvard University.
</item 70>

<item 71>
Tara Bray Smith
Tara Bray Smith (born September 1970) is an American author. She has produced the books "West of Then: A Mother, a Daughter, and a Journey Past Paradise" (2004)
and "Betwixt" (2007).
</item 71>

<item 72>
Diana E. H. Russell
Diana E. H. Russell (born 6 November 1938) is a feminist writer and activist. Born and raised in Cape Town, South Africa, she moved to England in 1957, and then
to the United States in 1961. For the past 45 years she has been engaged in research on sexual violence against women and girls. She has written numerous books
and articles on rape, including marital rape, femicide, incest, misogynist murders of women, and pornography. For "The Secret Trauma", she was co-recipient of
the 1986 C. Wright Mills Award. She was also the recipient of the 2001 Humanist Heroine Award from the American Humanist Association. She was also an organizer
of the First International Tribunal on Crimes against Women, in Brussels in March 1976.
</item 72>

<item 73>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 73>

<item 74>
John von Neumann
Von Neumann founded the field of continuous geometry. It followed his path-breaking work on rings of operators. In mathematics, continuous geometry is an
analogue of complex projective geometry, where instead of the dimension of a subspace being in a discrete set 0, 1, ..., n, it can be an element of the unit
interval [0,1]. Von Neumann was motivated by his discovery of von Neumann algebras with a dimension function taking a continuous range of dimensions, and the
first example of a continuous geometry other than projective space was the projections of the hyperfinite type II factor.
</item 74>

<item 75>
Freeway Fighter
Freeway Fighter is a single-player roleplaying gamebook written by Ian Livingstone, illustrated by Kevin Bulmer and originally published in 1985 by Puffin
Books. It was later republished by Wizard Books in 2005. It forms part of Steve Jackson and Ian Livingstone's "Fighting Fantasy" series. It is the 13th in the
series in the original Puffin series () and 23rd in the modern Wizard series ().
</item 75>

<item 76>
Ready Player One
Ready Player One is a 2011 LitRPG science fiction novel, and the debut novel of American author Ernest Cline. The story, set in a dystopian 2040s, follows
protagonist Wade Watts on his search for an Easter egg in a worldwide virtual reality game, the discovery of which will lead him to inherit the game creator's
fortune. Cline sold the rights to publish the novel in June 2010, in a bidding war to the Crown Publishing Group (a division of Random House). The book was
published on August 16, 2011. An audiobook was released the same day; it was narrated by Wil Wheaton, who was mentioned briefly in one of the chapters. In 2012,
the book received an Alex Award from the Young Adult Library Services Association division of the American Library Association and won the 2012 Prometheus
Award.
</item 76>

<item 77>
The Vet's Daughter
"The Vet's Daughter" is the fictional tale of Alice Rowlands, the daughter of a South London veterinarian in the Edwardian era. Alice's father is a bully who
rules their repressed house through terror. Alice's frail mother dies and is swiftly replaced in the family home by her father's brash and sexually savvy new
girlfriend. The confusion and abuse heaped on Alice combined with her ultimate optimism lead to her discovering her own occult powers, with disastrous results.
The quality of the writing and of that "innocent eye which observes with childlike simplicity the most fantastic or the most ominous occurrence" was praised by
Graham Greene.
</item 77>

<item 78>
Morgan Crofton
Morgan Crofton (1826, Dublin, Ireland – 1915, Brighton, England) was an Irish mathematician who contributed to the field of geometric probability theory. He
also worked with James Joseph Sylvester and contributed an article on probability to the 9th edition of the Encyclopædia Britannica. Crofton's formula is named
in his honour.
</item 78>

<item 79>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 79>

<item 80>
Parallel Worlds (book)
Parallel Worlds: A Journey Through Creation, Higher Dimensions, and the Future of the Cosmos is a popular science book by Michio Kaku first published in 2004.
</item 80>

<item 81>
Iain R. Edgar
Iain Edgar (born 1948) is a social anthropologist at Durham University. He is a leading expert in the field of dreams and dreaming, and a specialist in altered
states of consciousness and mental health. Starting his career in social work, Edgar received a PhD from the University of Keele, where he studied under Ronnie
Frankenberg. His thesis "Dreamwork, Anthropology and the Caring Professions: A Cultural Approach to Dreamwork" discusses a wide range of psychodynamic
possibilities and develops a method to work with dreams within a professional care environment.
</item 81>

<item 82>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 82>

<item 83>
Anla Courtis
Alan Courtis was born in Buenos Aires, Argentina on February 22, 1972. He studied classical guitar, piano, theory and composition. He holds a degree in
Communication Science from the University of Buenos Aires, where he currently runs an annual music workshop. He played electric guitar in diverse bands and in
1993 he co-founded the group Reynols. With this group he has released more than one hundred CDs and vinyls worldwide in labels like Trente Oiseaux, Digital
Narcis, Drone Records, Locust, Sedimental, Beta-Lactam Ring Records, Celebrate Psi Phenomenon, RRR, Audiobot Records, Roaratorio, JDK, Reverse, Matching Head,
American Tapes, Last Visible Dog, Carbon Records, Mikroton, etc.
</item 83>

<item 84>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 84>

<item 85>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 85>

<item 86>
Fictional universe of Harry Potter
The fictional universe of British author J.K. Rowling's Harry Potter series of fantasy novels comprises two distinct societies: the Wizarding World and the
Muggle world. In the novels, the Muggle world is the world inhabited by the non-magical majority, with which the Wizarding world exists coextensively, albeit
mostly remaining hidden from the non-magical humans. The plot of the series is set in 1990s Britain, but in a veiled and separate shadow society wherein magic
is commonly used and practised, and those who can use it live in self - enforced seclusion, hiding their abilities from the rest of the world. The term
``Wizarding World ''refers to the global wizard community that lives hidden in parallel with the Muggle world; the different terms refer to different
communities within the same area rather than separate planets or worlds. Any new works taking place in this universe are released under the`` J.K. Rowling's
Wizarding World'' brand.
</item 86>

<item 87>
Age of Enlightenment
The first significant work that expressed scientific theory and knowledge expressly for the laity, in the vernacular, and with the entertainment of readers in
mind, was Bernard de Fontenelle's Conversations on the Plurality of Worlds (1686). The book was produced specifically for women with an interest in scientific
writing and inspired a variety of similar works. These popular works were written in a discursive style, which was laid out much more clearly for the reader
than the complicated articles, treatises, and books published by the academies and scientists. Charles Leadbetter's Astronomy (1727) was advertised as "a Work
entirely New" that would include "short and easie  [sic] Rules and Astronomical Tables." The first French introduction to Newtonianism and the Principia was
Eléments de la philosophie de Newton, published by Voltaire in 1738. Émilie du Châtelet's translation of the Principia, published after her death in 1756, also
helped to spread Newton's theories beyond scientific academies and the university.
</item 87>

<item 88>
David Kristian
David Kristian has been involved in audio for media since the early 1980s, when he first started work as an animation and experimental filmmaker at a
New-Brunswick, Canada TV station. Upon relocating to Montreal, Kristian decided to abandon film-making in order to focus on a music career, first as a solo
artist, then as the keyboardist and synthesist for the group Psyche, with whom he recorded "The Influence" in Germany.
</item 88>

<item 89>
Karl Popper
In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University
College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the
Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to
become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific
method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he
remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last
months of her life; she died in November that year.
</item 89>

<item 90>
Charles T. Kowal
Charles Thomas Kowal (November 8, 1940 – November 28, 2011) was an American astronomer known for his observations and discoveries in the Solar System. As a
staff astronomer at Caltech's Mount Wilson and Palomar Mountain observatories between 1961 and 1984, he found the first of a new class of Solar System objects,
the centaurs, discovered two moons of the planet Jupiter, and discovered or co-discovered a number of asteroids, comets and supernovae. He was awarded the James
Craig Watson Medal for his contributions to astronomy in 1979.
</item 90>

<item 91>
Alfred North Whitehead
Whitehead has had some influence on philosophy of business administration and organizational theory. This has led in part to a focus on identifying and
investigating the effect of temporal events (as opposed to static things) within organizations through an “organization studies” discourse that accommodates a
variety of 'weak' and 'strong' process perspectives from a number of philosophers. One of the leading figures having an explicitly Whiteheadian and
panexperientialist stance towards management is Mark Dibben, who works in what he calls "applied process thought" to articulate a philosophy of management and
business administration as part of a wider examination of the social sciences through the lens of process metaphysics. For Dibben, this allows "a comprehensive
exploration of life as perpetually active experiencing, as opposed to occasional – and thoroughly passive – happening." Dibben has published two books on
applied process thought, Applied Process Thought I: Initial Explorations in Theory and Research (2008), and Applied Process Thought II: Following a Trail Ablaze
(2009), as well as other papers in this vein in the fields of philosophy of management and business ethics.
</item 91>

<item 92>
Andy Serkis
In 2015, Serkis began playing Ulysses Klaue in the Marvel Cinematic Universe, beginning with Avengers: Age of Ultron, which will be followed by Black Panther
(2018). Serkis has his own production company and motion capture workshop, The Imaginarium Studios in London, which he used for Jungle Book. He made his
directorial debut with Imaginarium's 2017 film Breathe.
</item 92>

<item 93>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 93>

<item 94>
Karl Popper
He worked in street construction for a short amount of time, but was unable to cope with the heavy labour. Continuing to attend university as a guest student,
he started an apprenticeship as cabinetmaker, which he completed as a journeyman. He was dreaming at that time of starting a daycare facility for children, for
which he assumed the ability to make furniture might be useful. After that he did voluntary service in one of psychoanalyst Alfred Adler's clinics for children.
In 1922, he did his matura by way of a second chance education and finally joined the University as an ordinary student. He completed his examination as an
elementary teacher in 1924 and started working at an after-school care club for socially endangered children. In 1925, he went to the newly founded
Pädagogisches Institut and continued studying philosophy and psychology. Around that time he started courting Josefine Anna Henninger, who later became his
wife.
</item 94>

<item 95>
Karl Popper
After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back
again to the United Kingdom in 1986, settling in Kenley, Surrey.
</item 95>

<item 96>
Jane Leslie Conly
Jane Leslie Conly (born 1948) is an American author, the daughter of author Robert C. O'Brien. She started her literary work by finishing the manuscript for her
father's "Z for Zachariah" in 1974 after his death.
</item 96>

<item 97>
Albert Tyler (biologist)
Tyler was born in Brooklyn, New York. He attended Columbia University majoring in chemistry. When he started graduate studies he took interest in the work of
Thomas Hunt Morgan. Morgan took Tyler, and several other graduate students and research fellows with him, to the California Institute of Technology when he was
hired to establish the new Division of Biology. Tyler completed his Ph.D. studies on reproductive biology and was appointed to the faculty at Caltech.
</item 97>

<item 98>
Bioscience Horizons
Bioscience Horizons is an online scientific journal which publishes bioscience research. The journal has two aims: a) to publish high-quality research from
students, both undergraduate and Masters. b) to enable student authors to directly experience the process of academic publication, as corresponding authors. In
2014, the journal went international, attracting high-quality manuscript submissions from all over the world. Academic reviewers, who are experts in their
fields, assess manuscripts as rigorously as they would for other journals. "Bioscience Horizons" is published by a consortium of UK universities in partnership
with Oxford University Press and was established in 2008.
</item 98>

<item 99>
Business @ the Speed of Thought
Business @ the Speed of Thought is a book written by Bill Gates and Collins Hemingway in 1999. It discusses how business and technology are integrated, and
explains how digital infrastructures and information networks can help someone get an edge on the competition.
</item 99>

<item 100>
William Coperthwaite
William Coperthwaite attended Bowdoin College in Brunswick, Maine, where he majored in art history. His extra-curricular activities included track and pole
vaulting, and he served as vice-president of the Outing Club. He later enrolled in the innovative Putney Graduate School of Teacher Education (Antioch
University New England) Master's degree program and in 1972 was awarded a Ph.D in education from Harvard University. Coperthwaite's Harvard research examined
the process of instructing groups of students on yurt construction. His dissertation was on native Alaskan culture. One of the many yurts he built leading
student groups (in 1976 on the new campus of World College West in Marin County, California) became the subject of a student-composed song; "Yurt Fever". Its
final verse concluded with "...a person can stray all over the place, but a Yurt is always a round".
</item 100>
=== END ITEM id=5eb2494fb762cefb ===
