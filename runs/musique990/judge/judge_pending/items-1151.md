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

This file has 2 items.

=== ITEM id=dc09acaaf513b6a9 ===
Gold sentences and facts:
Sentence 0: Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels (1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed (1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
  Fact 0.0: Aaron Spelling was born on April 22, 1923.
  Fact 0.1: Aaron Spelling died on June 23, 2006.
  Fact 0.2: Aaron Spelling was an American film and television producer.
  Fact 0.3: Aaron Spelling's works include the TV program Charlie's Angels (1976–81).
  Fact 0.4: Aaron Spelling's works include the TV program The Love Boat (1977–86).
  Fact 0.5: Aaron Spelling's works include the TV program Hart to Hart (1979–84).
  Fact 0.6: Aaron Spelling's works include the TV program Dynasty (1981–89).
  Fact 0.7: Aaron Spelling's works include the TV program Beverly Hills, 90210 (1990–2000).
  Fact 0.8: Aaron Spelling's works include the TV program 7th Heaven (1996–2007).
  Fact 0.9: Aaron Spelling's works include the TV program Charmed (1998–2006).
  Fact 0.10: Aaron Spelling also served as producer of Mod Squad (1968-1973).
  Fact 0.11: Aaron Spelling also served as producer of The Rookies (1972-1976).
  Fact 0.12: Aaron Spelling also served as producer of Sunset Beach (1997-1999).
Sentence 1: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and was later syndicated to cable television for rebroadcast.
  Fact 1.0: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film.
  Fact 1.1: The Wild Women of Chastity Gulch was directed by Philip Leacock.
  Fact 1.2: The Wild Women of Chastity Gulch stars Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel.
  Fact 1.3: The Wild Women of Chastity Gulch was executive produced by Aaron Spelling.
  Fact 1.4: The Wild Women of Chastity Gulch premiered on ABC on October 31, 1982.
  Fact 1.5: The Wild Women of Chastity Gulch was later syndicated to cable television for rebroadcast.
Sentence 2: Growing Up American: How Vietnamese Children Adapt to Life in the United States, by Min Zhou and Carl L. Bankston III is one of the most influential books on the Vietnamese American experience. Published in 1998 by the Russell Sage Foundation, it is widely used in college classes on international migration, contemporary American history, and Asian Studies. The book emphasizes the role of Vietnamese communities in promoting the adaptation of Vietnamese American young people.
  Fact 2.0: Growing Up American: How Vietnamese Children Adapt to Life in the United States is a book by Min Zhou and Carl L. Bankston III.
  Fact 2.1: Growing Up American is one of the most influential books on the Vietnamese American experience.
  Fact 2.2: Growing Up American was published in 1998 by the Russell Sage Foundation.
  Fact 2.3: Growing Up American is widely used in college classes on international migration.
  Fact 2.4: Growing Up American is widely used in college classes on contemporary American history.
  Fact 2.5: Growing Up American is widely used in college classes on Asian Studies.
  Fact 2.6: Growing Up American emphasizes the role of Vietnamese communities in promoting the adaptation of Vietnamese American young people.

Retrieved items:
<item 1>
The Proud and Profane
The Proud and Profane is a 1956 dramatic war romance made by William Perlberg-George Seaton Productions for Paramount Pictures. It was directed by George Seaton
and produced by William Perlberg, from a screenplay by George Seaton, based on the 1953 novel "The Magnificent Bastards" by Lucy Herndon Crockett. The film
stars William Holden and Deborah Kerr with Thelma Ritter, Dewey Martin, William Redfield and Peter Hansen in supporting roles.
</item 1>

<item 2>
Texar's Revenge, or, North Against South
Texar's Revenge, or, North Against South () is the full title of the English translation of the novel written by the French science-fiction author Jules Verne,
and centers on the story of James Burbank, an antislavery northerner living near Jacksonville, Florida, and Texar, a pro-slavery southerner who holds a vendetta
against Burbank. Originally published in France in 1887, the book received a tepid reaction upon its release in the United States, partly because of Verne's
inexpertise regarding some details of the American Civil War, and has since fallen into obscurity compared to many of Verne's other works.
</item 2>

<item 3>
Seventeen (Tarkington novel)
Seventeen: A Tale of Youth and Summer Time and the Baxter Family Especially William is a humorous novel by Booth Tarkington that gently satirizes first love, in
the person of a callow 17-year-old, William Sylvanus Baxter. "Seventeen" takes place in a small city in the Midwestern United States shortly before World War I.
It was published as sketches in the "Metropolitan Magazine" in 1914, and collected in a single volume in 1916, when it was the bestselling novel in the United
States.
</item 3>

<item 4>
Prodigal Daughters
Prodigal Daughters is a lost 1923 American silent societal drama film produced by Famous Players-Lasky and distributed through Paramount Pictures. The film
stars Gloria Swanson and was directed by Sam Wood. It is based on a novel of the same name by Joseph Hocking.
</item 4>

<item 5>
Audrey Rose (novel)
Audrey Rose is a novel written by Frank De Felitta, published in 1975. about a couple confronted with the idea that their young daughter might be the
reincarnation of another man's child. The book was inspired by an incident in which De Felitta's young son began displaying unusual talents and interests,
leading an occultist to suggest to De Felitta that the child might be remembering a previous life. The book was followed by a 1982 sequel, "For Love of Audrey
Rose".
</item 5>

<item 6>
Norma K. Hemming
Norma Kathleen Hemming (born September 1928 in Ilford, Essex, London, England – d. 4 July 1960 in Melbourne, Australia) was a British-Australian writer of
science fiction and romance novels. She was Australia's first significant female science fiction writer. As N. K. Hemming published twenty stories in the 1950s,
and also wrote and appeared in a series of plays that were performed at Australian science fiction conventions. Under the name Nerina Hilliard, she also wrote 8
romance novels for Mills & Boon. She is now commemorated by the Australian Science Fiction Foundation through the Norma K. Hemming Award, inaugurated at the
World Science Fiction Convention in Melbourne in September 2010.
</item 6>

<item 7>
The Soul of Guilda Lois
The Soul of Guilda Lois is a 1919 British silent drama film directed by Frank Wilson and starring Violet Hopson, Basil Gill and Cameron Carr. It is based on a
novel by Newman Flower and is often known by the alternative title of A Soul's Crucifixion.
</item 7>

<item 8>
Wild Women
Wild Women is a 1918 American comedy western film directed by John Ford and featuring Harry Carey. The film is considered to be lost.
</item 8>

<item 9>
Growing Up American
Growing Up American: How Vietnamese Children Adapt to Life in the United States, by Min Zhou and Carl L. Bankston III is one of the most influential books on
the Vietnamese American experience. Published in 1998 by the Russell Sage Foundation, it is widely used in college classes on international migration,
contemporary American history, and Asian Studies. The book emphasizes the role of Vietnamese communities in promoting the adaptation of Vietnamese American
young people.
</item 9>

<item 10>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 10>

<item 11>
Mary Chesnut's Civil War
Mary Chesnut's Civil War is an annotated collection of the diaries of Mary Boykin Chesnut, an upper-class planter who lived in South Carolina during the
American Civil War. The diaries were extensively annotated by historian C. Vann Woodward and published by Yale University Press in 1981. For his work on the
book, Woodward was awarded the 1982 Pulitzer Prize for History.
</item 11>

<item 12>
Eiluned Lewis
Born in Penstrowed near Newtown, Montgomeryshire, Lewis was educated at Levana School, Wimbledon, and Westfield College, London. She had a long period of work
on the "Sunday Times", where she became assistant editor, and from 1944 until her death in 1979 she also wrote for the magazine "Country Life".
</item 12>

<item 13>
A Shadow on the Glass
The series follows the characters Llian, a brilliant chronicler from the College of Histories in Chanthed, and Karan, a young woman who owns the humble lands of
Gothryme. "A Shadow on the Glass" was published in 1998 by Penguin Books.
</item 13>

<item 14>
Elaine H. Kim
Elaine H. Kim is a writer, editor and professor in Asian American Studies at the University of California, Berkeley. Some of her books are "Dangerous Women:
Gender and Korean Nationalism" (co-editor with Chungmoo Choi); "Making More Waves: New Writing by Asian American Women" (co-editor with Lilia V. Villanueva and
Asian Women United of California); and "East to America: Korean-American Life Stories" (co-editor with Eui-Young Yu). Kim has also produced several videos about
Asian American women.
</item 14>

<item 15>
The Homo Handbook
The Homo Handbook: Getting in Touch with Your Inner Homo: A Survival Guide for Lesbians and Gay Men was published in 1996 by Simon & Schuster's Fireside Books
imprint. Written by comedian Judy Carter, the self-help book for the LGBTQ community won the Lambda Literary Award for Best Humor Book at the 9th Lambda
Literary Awards. The book is a comedic guidebook that addresses issues such as coming out, dating, and dealing with discrimination.
</item 15>

<item 16>
Margaret Blair Young
Margaret Blair Young (born 1955) is an American author, filmmaker, and writing instructor who taught for thirty years at Brigham Young University.
</item 16>

<item 17>
Mary Jane Ward
Mary Jane Ward (August 27, 1905 in Fairmount, Indiana - February 17, 1981, in Tucson, Arizona) was an American novelist whose semi-autobiographical book "The
Snake Pit" was made into an Oscar-winning film.
</item 17>

<item 18>
Erewhon Revisited
Erewhon Revisited Twenty Years Later, Both by the Original Discoverer of the Country and by His Son (1901) is a satirical novel by Samuel Butler, forming a
belated sequel to his "Erewhon" (1872). "The Cambridge History of English and American Literature" judges that it "has less of the free imaginative play of its
predecessor…but, in sharp brilliance of wit and criticism, in intellectual unity and coherence, it surpasses "Erewhon"".
</item 18>

<item 19>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 19>

<item 20>
The Long Lavender Look
The Long Lavender Look (1970) is the twelfth novel in the Travis McGee series by John D. MacDonald. After the preceding book, "Dress Her in Indigo", which was
largely set in Mexico, "The Long Lavender Look" not only returns to McGee's usual haunt of Florida, but is almost entirely set in one tiny town deep in the
rural part of the state.
</item 20>

<item 21>
Raymond Carver
Carver was born in Clatskanie, Oregon, a mill town on the Columbia River, and grew up in Yakima, Washington, the son of Ella Beatrice (née Casey) and Clevie
Raymond Carver. His father, a sawmill worker from Arkansas, was a fisherman and heavy drinker. Carver's mother worked on and off as a waitress and a retail
clerk. His brother, James Franklin Carver, was born in 1943.
</item 21>

<item 22>
True Grit (2010 film)
True Grit is a 2010 American Revisionist Western film directed, written, produced, and edited by the Coen brothers and executively produced by Steven Spielberg.
It is the second adaptation of Charles Portis' 1968 novel of the same name, which was previously released in 1969 starring John Wayne and Glen Campbell. This
version stars Hailee Steinfeld as Mattie Ross and Jeff Bridges as Deputy U.S. Marshal Reuben J. "Rooster" Cogburn, along with Matt Damon, Josh Brolin, and Barry
Pepper.
</item 22>

<item 23>
Mary Birdsall
Mary B. Thistlethwaite Birdsall (1828–1894) was born in Pennsylvania to English immigrants. She grew up on a farm near Richmond, Indiana, where she married
Thomas Birdsall in 1848. They had three sons together. She was a journalist, a suffragist, and a temperance worker. She began her journalism career as the
woman's editor at the "Indiana Farmer" newspaper. For about five years she owned "The Lily", a newspaper for women, which she purchased from suffragist Amelia
Bloomer in 1854. She helped organize the second women's rights convention in Indiana. At that Indiana Convention in 1852, she was elected to be secretary for
the newly formed Indiana Woman's Suffrage Association (IWSA), eventually becoming president of the organization. Birdsall was a vice-president at the fourth
National Women's Rights Convention in Cleveland, Ohio, in 1853. She was among the first three women to address the Indiana legislature to present the 1859
Women's Rights Petition, speaking for a half-hour in support of women's suffrage.
</item 23>

<item 24>
Thrill of a Lifetime
Thrill of a Lifetime is a television reality series (before that term was coined) created by Sidney M. Cohen (who also directed many of the episodes) and Willie
Stein. It was telecast from 1981 to 1988 in Canada on the CTV network. "Thrill of a Lifetime" gave viewers the chance to live their dreams, with thrills ranging
from daredevil adventures to the romantic. The program was hosted by Doug Paulson, with Teri Austin joining as co-host later in its run. One of the program's
more notable episodes was in its first season, when it arranged for an aspiring model named Shannon Tweed to pose for Playboy, which led to her becoming 1982's
Playmate of the Year and launching an acting career.
</item 24>

<item 25>
Impossible Motherhood
Impossible Motherhood (full title: Impossible Motherhood: Testimony of an Abortion Addict) is a memoir by Irene Vilar. It is the second memoir published by
Vilar, the first being "The Ladies’ Gallery".
</item 25>

<item 26>
Rooster Cogburn (film)
Rooster Cogburn is a 1975 American Western adventure film directed by Stuart Millar and starring John Wayne (in his penultimate film), reprising his role as
U.S. Marshal Reuben J. "Rooster" Cogburn, and Katharine Hepburn. Written by Martha Hyer, based on the character Rooster Cogburn created by Charles McColl Portis
in his 1968 western novel "True Grit", the film is about an aging one-eyed lawman whose badge was recently suspended for a string of routine arrests that ended
in bloodshed. To earn back his badge, he is tasked with bringing down a ring of bank robbers that has hijacked a wagon shipment of nitroglycerin. He is helped
by a spinster searching for her father's killer. "Rooster Cogburn" is a sequel to the 1969 film "True Grit".
</item 26>

<item 27>
Fleur Adcock
Fleur Adcock; the oldest of two sisters; was born in Papakura by Cyril John Adcock and Irene Robinson Adcock. She spent eight (8) years in England. Marilyn
Duckworth; her sibling is the novelist. Fleur Adcock studied Classics at Victoria University of Wellington, graduating with an MA. She worked as an assistant
lecturer and later an assistant librarian at the University of Otago in Dunedin until 1962. She was married to two famous New Zealand literary personalities. In
August 1952, she married Alistair Campbell (divorced 1958). Then in February 1962 she married Barry Crump, divorcing in 1963.
</item 27>

<item 28>
The Two of Us: My Life with John Thaw
The Two of Us: My Life with John Thaw () is a 2004 biography written by British actress Sheila Hancock. It is a double biography that focuses on the lives of
both Sheila Hancock and her husband John Thaw (also an actor), and tells the story of their lives and their 28-year marriage.
</item 28>

<item 29>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 29>

<item 30>
Histoire de ma vie
From 1838 to 1960, all the editions of the memoirs were derived from the bowdlerized editions produced in German and French in the early nineteenth century.
Arthur Machen used one of these inaccurate versions for his English translation published in 1894 which remained the standard English edition for many years.
</item 30>

<item 31>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 31>

<item 32>
Gladys Bronwyn Stern
Gladys Bronwyn Stern or GB Stern (17 June 1890 – 20 September 1973), born Gladys "Bertha" Stern in London, England, wrote many novels, short stories, plays,
memoirs, biographies and literary criticism.
</item 32>

<item 33>
Everywoman's Husband
Everywoman's Husband is a 1918 American silent drama film directed by Gilbert P. Hamilton and starring Gloria Swanson. A print of the film is preserved at the
UCLA Film and Television Archive.
</item 33>

<item 34>
Book of Ruth
The Book of Ruth (Hebrew: מגילת רות ‎, Megilath Ruth, ``the Scroll of Ruth '', one of the Five Megillot) is included in the third division, or the Writings
(Ketuvim), of the Hebrew Bible; in most Christian canons it is treated as a history book and placed between Judges and 1 Samuel, as it is set`` in the days when
the judges judged'', although the Syriac Christian tradition places it later, between Ecclesiastes and the Song of Songs. It is named after its central figure,
Ruth the Moabitess, the great - grandmother of David.
</item 34>

<item 35>
To Kill a Mockingbird
Born in 1926, Harper Lee grew up in the Southern town of Monroeville, Alabama, where she became close friends with soon-to-be famous writer Truman Capote. She
attended Huntingdon College in Montgomery (1944–45), and then studied law at the University of Alabama (1945–49). While attending college, she wrote for campus
literary magazines: Huntress at Huntingdon and the humor magazine Rammer Jammer at the University of Alabama. At both colleges, she wrote short stories and
other works about racial injustice, a rarely mentioned topic on such campuses at the time. In 1950, Lee moved to New York City, where she worked as a
reservation clerk for British Overseas Airways Corporation; there, she began writing a collection of essays and short stories about people in Monroeville.
Hoping to be published, Lee presented her writing in 1957 to a literary agent recommended by Capote. An editor at J. B. Lippincott , who bought the manuscript,
advised her to quit the airline and concentrate on writing. Donations from friends allowed her to write uninterrupted for a year.
</item 35>

<item 36>
The Education of Shelby Knox
The Education of Shelby Knox is 2005 documentary film that tells the coming-of-age story of public speaker and feminist Shelby Knox, a teenager who joins a
campaign for comprehensive sex education in the high schools of Lubbock, Texas. TEOSK was an official selection of the Sundance Film Festival in 2005 and aired
on PBS’ "P.O.V." series that same year. It was directed and produced by Marion Lipschutz and Rose Rosenblatt.
</item 36>

<item 37>
Hazel Miner
After her death, she became a national American heroine. Her actions were celebrated in a folk ballad and were published in many newspaper and magazine articles
in the subsequent decades.
</item 37>

<item 38>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 38>

<item 39>
Kidnapping of Colleen Stan
In 1996, American rock band Elysian Fields released a song titled ``Jack in the Box ''for their debut studio album, Bleed Your Cedar, which was made available
for purchase that same year. Its lyrical content delves into Stan's experience of being imprisoned by Cameron in the box under the bed he shared with his wife,
and alludes to the power he had over her. The case inspired the name for Richard Ramirez's Texas experimental noise group Black Leather Jesus. In 2012, a short
opera piece composed by Patrik Jarlestam and Jonas Bernander was based on the kidnapping, and premiered in Stockholm, Sweden under the name of Den 4444: e dagen
(The 4444th day). Additionally, the main plot of The Poughkeepsie Tapes (2007) was based on this case. An updated version of Stan's story, Colleen Stan, The
Simple Gifts of Life by Jim Green, was published in 2009. On September 10, 2016, a television movie based on the case titled Girl in the Box premiered on
Lifetime Network; the movie was followed by a two - hour documentary called Colleen Stan: Girl in the Box.
</item 39>

<item 40>
Piper Chapman
Piper Elizabeth Chapman is a fictional character (played by Taylor Schilling) and the protagonist of the Netflix series Orange Is the New Black. She is based on
Piper Kerman, author of the non-fiction book Orange Is the New Black: My Year in a Women's Prison, upon which the series is based. Schilling was nominated for
awards in both comedy and drama categories for this role.
</item 40>

<item 41>
Age of Enlightenment
Francesco Algarotti, writing for a growing female audience, published Il Newtonianism per le dame, which was a tremendously popular work and was translated from
Italian into English by Elizabeth Carter. A similar introduction to Newtonianism for women was produced by Henry Pembarton. His A View of Sir Isaac Newton's
Philosophy was published by subscription. Extant records of subscribers show that women from a wide range of social standings purchased the book, indicating the
growing number of scientifically inclined female readers among the middling class. During the Enlightenment, women also began producing popular scientific works
themselves. Sarah Trimmer wrote a successful natural history textbook for children titled The Easy Introduction to the Knowledge of Nature (1782), which was
published for many years after in eleven editions.
</item 41>

<item 42>
The Color Purple
Celie is a poor, uneducated, 14 - year - old girl living in the American South in the early 1900s. She writes letters to God because her father, Alphonso, beats
her harshly and rapes her continuously. Alphonso has already impregnated Celie once, a pregnancy that resulted in the birth of a boy she called Adam. Alphonso
takes the baby away shortly after his birth. Celie has a second child, a girl she called Olivia whom Alphonso also abducts. Celie's ailing mother dies after
cursing Celie on her deathbed.
</item 42>

<item 43>
Diana E. H. Russell
Diana E. H. Russell (born 6 November 1938) is a feminist writer and activist. Born and raised in Cape Town, South Africa, she moved to England in 1957, and then
to the United States in 1961. For the past 45 years she has been engaged in research on sexual violence against women and girls. She has written numerous books
and articles on rape, including marital rape, femicide, incest, misogynist murders of women, and pornography. For "The Secret Trauma", she was co-recipient of
the 1986 C. Wright Mills Award. She was also the recipient of the 2001 Humanist Heroine Award from the American Humanist Association. She was also an organizer
of the First International Tribunal on Crimes against Women, in Brussels in March 1976.
</item 43>

<item 44>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 44>

<item 45>
Megan McCafferty
Megan Fitzmorris McCafferty (born 1973) is an American author known for "The New York Times" bestselling Jessica Darling series of young adult novels published
between 2001 and 2009. McCafferty gained international attention in 2006 when novelist Kaavya Viswanathan was accused of plagiarizing the first two Jessica
Darling novels.
</item 45>

<item 46>
Dirty Dancing
"Dirty Dancing" is based in large part on screenwriter Eleanor Bergstein's own childhood: she is the younger daughter of a Jewish doctor from New York and had
spent summers with her family in the Catskills where she participated in "Dirty Dancing" competitions; she was also nicknamed "Baby" herself as a girl. In 1980,
Bergstein wrote a screenplay for the Michael Douglas film, "It's My Turn", however the producers cut an erotic dancing scene from the script, prompting her to
conceive a new story that took inspiration from her youth dance competitions. In 1984, she pitched the idea to MGM executive Eileen Miselle, who liked it and
teamed Bergstein with producer Linda Gottlieb. They set the film in 1963, with the character of Baby based on Bergstein's own life and the character of Johnny
based on the stories of Michael Terrace, a dance instructor whom Bergstein met in the Catskills in 1985 while she was researching the story. She finished the
script in November 1985, but management changes at MGM put the script into turnaround, or limbo.
</item 46>

<item 47>
Love and War in the Apennines
Love and War in the Apennines is a 1971 Second World War memoir (with some changes of names and people and places, and some composite characters) by Eric Newby.
It was dramatised as the 2001 film "In Love and War" starring Callum Blue and Barbora Bobuľová.
</item 47>

<item 48>
Eleanor Greatorex
Eleanor Greatorex was born in 1854 in New York City. Her mother was Eliza Pratt Greatorex and her sister, Kathleen Greatorex.
</item 48>

<item 49>
The Lord of the G-Strings: The Femaleship of the String
The Lord of the G-Strings: The Femaleship of the String is a 2003 American made for cable erotic film written and directed by Terry M. West. It is based on the
novel "The Lord of the Rings" by J. R. R. Tolkien.
</item 49>

<item 50>
I Know Why the Caged Bird Sings
I Know Why the Caged Bird Sings is a 1969 autobiography about the early years of American writer and poet Maya Angelou. The first in a seven - volume series, it
is a coming - of - age story that illustrates how strength of character and a love of literature can help overcome racism and trauma. The book begins when three
- year - old Maya and her older brother are sent to Stamps, Arkansas, to live with their grandmother and ends when Maya becomes a mother at the age of 16. In
the course of Caged Bird, Maya transforms from a victim of racism with an inferiority complex into a self - possessed, dignified young woman capable of
responding to prejudice.
</item 50>

<item 51>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 51>

<item 52>
The Last Crossing
A rethinking of the genre of the "western", "The Last Crossing" is a tale of interwoven lives and stories taking place in the last half of the 19th century,
travelling from England to the United States and the Canadian west.
</item 52>

<item 53>
A Kid for Two Farthings
A Kid for Two Farthings is a 1953 novel by the British writer Wolf Mankowitz, based on the author's experiences of growing up within a Jewish community in
London's East End.
</item 53>

<item 54>
Walk on the Wild Side (Lou Reed song)
The lyrics, describing a series of individuals and their journeys to New York City, refer to several of the regular ``superstars ''at Andy Warhol's New York
studio, the Factory, namely Holly Woodlawn, Candy Darling, Joe Dallesandro, Jackie Curtis and Joe Campbell (referred to in the song by his nickname Sugar Plum
Fairy). Candy Darling was also the subject of Reed's earlier song for The Velvet Underground,`` Candy Says''.
</item 54>

<item 55>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 55>

<item 56>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 56>

<item 57>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 57>

<item 58>
A Jury of Her Peers
"A Jury of Her Peers", written in 1917, is a short story by Susan Glaspell, loosely based on the 1900 murder of John Hossack (not the famed abolitionist), which
Glaspell covered while working as a journalist for the Des Moines Daily News. It is seen as an example of early feminist literature because two female
characters are able to solve a mystery that the male characters cannot. They are aided by their knowledge of women's psychology.
</item 58>

<item 59>
Bridge of Scarlet Leaves
Bridge of Scarlet Leaves is a 2012 novel by Kristina McMorris, set during the Japanese American internment of World War II. McMorris has stated that she was
inspired to write the book due to her own mixed heritage and decided to call the book "Bridge of Scarlet Leaves" after reading a Japanese haiku.
</item 59>

<item 60>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 60>

<item 61>
Kate Kellaway
The daughter of the Australians Bill and Deborah Kellaway, she is the older sister of the journalist Lucy Kellaway. Both siblings were educated at the Camden
School for Girls, where their mother was a teacher, and at Lady Margaret Hall, Oxford, where Kate Kellaway read English.
</item 61>

<item 62>
The Machine Gunners
The Machine Gunners is a children's historical novel by Robert Westall, published by Macmillan in 1975. Set in northeastern England shortly after the Battle of
Britain (February 1941), it features children who find a crashed German aircraft with a machine gun and ammunition; they build a fortress and capture and
imprison a German gunner. The author also wrote a play based on the book, and others have adapted it for television and radio. A sequel, "Fathom Five", set two
years later, was published in 1979.
</item 62>

<item 63>
Lilian Turner
Lilian Turner (21 August 1867 – 25 August 1956), born Lilian Wattnall Burwell, was the elder sister of Ethel Turner and the daughter of Bennett George and Sarah
Jane Burwell. Bennett George Burwell died when Lilian was still a young child, and her mother married a widower, Henry Turner, a year later. Both Lilian and
Ethel would later take their step-father's name for their professional writing careers. Sarah and Henry had a daughter, Jeannie Rose (born 1873), but Henry died
suddenly in 1878. The following year, Sarah took her three daughters to Australia, where she met and married Charles Cope in Sydney.
</item 63>

<item 64>
Mary Anning
After her death in 1847, her unusual life story attracted increasing interest. An uncredited author in All the Year Round, edited by Charles Dickens, wrote of
her in 1865 that ``(t) he carpenter's daughter has won a name for herself, and has deserved to win it. ''It has often been claimed that her story was the
inspiration for the 1908 tongue - twister`` She sells seashells on the seashore'' by Terry Sullivan. In 2010, one hundred and sixty - three years after her
death, the Royal Society included Anning in a list of the ten British women who have most influenced the history of science.
</item 64>

<item 65>
Valley girl
Valley girl is a socio - economic stereotype depicting a class of women characterized by the colloquial California English dialect Valleyspeak and materialism.
</item 65>

<item 66>
The Dream Life of Balso Snell
The Dream Life of Balso Snell is a 1931 novel by American author Nathanael West. West's first novel, it presents a young man's immature and cynical search for
meaning in a series of dreamlike encounters inside the entrails of the Trojan Horse.
</item 66>

<item 67>
The Apple Dumpling Gang
The Apple Dumpling Gang is a 1971 novel by Jack Bickham, about a group of orphaned children during the California gold rush. They encounter a gambler who
reluctantly helps them, as well as a pair of hapless robbers who are after the gold the children have found.
</item 67>

<item 68>
Jane Leslie Conly
Jane Leslie Conly (born 1948) is an American author, the daughter of author Robert C. O'Brien. She started her literary work by finishing the manuscript for her
father's "Z for Zachariah" in 1974 after his death.
</item 68>

<item 69>
Johnny, You're Wanted
Johnny, You're Wanted is a 1956 British crime B-movie, directed by Vernon Sewell and starring John Slater. The film features famous strongwoman Joan Rhodes
performing her stage act.
</item 69>

<item 70>
The Turn of the Screw
On Christmas Eve, an unnamed narrator listens to Douglas, a friend, read a manuscript written by a former governess whom Douglas claims to have known and who is
now dead. The manuscript tells the story of how the young governess is hired by a man who has become responsible for his young nephew and niece after the deaths
of their parents. He lives mainly in London but also has a country house, Bly. He is uninterested in raising the children.
</item 70>

<item 71>
Sarah Stewart (author)
Sarah Stewart (born 1939) is an American author of children's books. She is married to David Small and lives in a manor house in Mendon, Michigan.
</item 71>

<item 72>
Tara Bray Smith
Tara Bray Smith (born September 1970) is an American author. She has produced the books "West of Then: A Mother, a Daughter, and a Journey Past Paradise" (2004)
and "Betwixt" (2007).
</item 72>

<item 73>
Zadie Smith
Smith was born Sadie Smith in Willesden in the north-west London borough of Brent to a Jamaican mother, Yvonne Bailey, and an English father, Harvey Smith. At
the age of 14, she changed her name to Zadie.Smith's mother grew up in Jamaica, and emigrated to England in 1969. Smith's parents divorced when she was a
teenager. She has a half-sister, a half-brother, and two younger brothers (one is the rapper and stand-up comedian Doc Brown, and the other is the rapper Luc
Skyz). As a child, Smith was fond of tap dancing, and in her teenage years, she considered a career in musical theatre. While at university, Smith earned money
as a jazz singer, and wanted to become a journalist. Despite earlier ambitions, literature emerged as her principal interest.
</item 73>

<item 74>
Valley Girls
``Valley Girls ''provides insight on the mysterious past of character Lily van der Woodsen (played by Kelly Rutherford as an adult and Brittany Snow as a
teenager) through a series of flashbacks to her life as a teenager in the 1980s. In the past, Lily runs away from her wealthy parents to live in the San
Fernando Valley with her sister Carol Rhodes (Krysten Ritter), the black sheep of the family. In the present, Lily's daughter Serena van der Woodsen (Blake
Lively) rebels against her mother while her classmates prepare for the Prom. The episode introduces the main cast of Valley Girls as guest actors.
</item 74>

<item 75>
Ten Silver Coins
Ten Silver Coins: The Drylings of Acchora is a young adult novel written by Andrew Kooman. It is a fantasy novel and its protagonist is Jill Strong. "Ten Silver
Coins" was Kooman's debut novel. Kooman wrote the majority of the book in 2004 while working in Asia. It is the first novel in a three-novel series.
</item 75>

<item 76>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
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
The Oregon Trail: Sketches of Prairie and Rocky-Mountain Life
The Oregon Trail: Sketches of Prairie and Rocky-Mountain Life (also published as The California & Oregon Trail) is a book written by Francis Parkman. It was
originally serialized in twenty-one installments in "Knickerbocker's Magazine" (1847–49) and subsequently published as a book in 1849. The book is a
first-person account of a 2-month summer tour in 1846 of the U.S. states of Nebraska, Wyoming, Colorado, and Kansas. Parkman was 23 at the time. The heart of
the book covers the three weeks Parkman spent hunting buffalo with a band of Oglala Sioux.
</item 78>

<item 79>
True Grit (1969 film)
True Grit is a 1969 American western film. It is the first film adaptation of Charles Portis' 1968 novel of the same name. The screenplay was written by
Marguerite Roberts. The film was directed by Henry Hathaway and starred Kim Darby as Mattie Ross and John Wayne as U.S. Marshal Rooster Cogburn. Wayne won his
only Academy Award for his performance in this film and reprised his role for the 1975 sequel Rooster Cogburn.
</item 79>

<item 80>
The Goddess of Sagebrush Gulch
The Goddess of Sagebrush Gulch is a 1912 American short silent Western film directed by D. W. Griffith and starring Blanche Sweet.
</item 80>

<item 81>
Ernest K. Gann
Ernest Kellogg Gann (October 13, 1910 – December 19, 1991) was an American aviator, author, sailor, and conservationist. He is known for his novels "Island in
the Sky" and "The High and the Mighty" and his classic memoir of early commercial aviation "Fate Is the Hunter", all of which were made into major motion
pictures.
</item 81>

<item 82>
True Grit (1969 film)
Frank Ross (John Pickard) is murdered by his hired hand, Tom Chaney (Jeff Corey). Ross's young daughter, Mattie (Kim Darby), travels to Fort Smith, Arkansas,
where she hires aging U.S. Marshal Reuben ``Rooster ''J. Cogburn (John Wayne) to bring Chaney in, raising his fee by shrewdly horse trading with Colonel
Stonehill (Strother Martin). Mattie has heard that Cogburn has`` true grit.'' She gives him a payment to track and capture Chaney, who has taken up with outlaw
``Lucky ''Ned Pepper (Robert Duvall) in Indian Territory (modern - day Oklahoma).
</item 82>

<item 83>
The Rebel Angels
First published by Macmillan of Canada in 1981, "The Rebel Angels" is the first of the three connected novels of Davies' "Cornish Trilogy". It was followed by
"What's Bred in the Bone" (1985), and "The Lyre of Orpheus" (1988). It did not quite attain the popularity of the Deptford Trilogy.
</item 83>

<item 84>
John Carteret Pilkington
John Carteret Pilkington (1730-1763) was an Irish singer and writer who left lively memoirs of his early life and collaborated on the memoirs of his mother
Laetitia Pilkington.
</item 84>

<item 85>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 85>

<item 86>
Redeeming Love
Redeeming Love, by Francine Rivers is a historical romance novel set in the 1850s Gold Rush in California. The story is inspired by the Book of Hosea from the
Bible. Its central theme is the redeeming love of God towards sinners.
</item 86>

<item 87>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 87>

<item 88>
Hamaar Sautan Hamaar Saheli
Hamaar Sautan Hamaar Saheli follows the journey of two women in rural North India. Chanda is a lively tribal girl who is forcefully married off by her alcoholic
father to the elder, womanizing Thakur Nirbhay Singh. After marriage, Chanda discovers that Nirbhay is already married to the docile and submissive Asha. This
is a story of how the two women unite to fight against the man who has deceived them both.
</item 88>

<item 89>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 89>

<item 90>
Tumbleweeds (1925 film)
Tumbleweeds is a 1925 American Western film starring and produced by William S. Hart. It depicts the Cherokee Strip land rush of 1893. The film is said to have
influenced the Oscar-winning 1931 Western "Cimarron", which also depicts the land rush. The 1939 Astor Pictures' re-release of "Tumbleweeds" includes an
8-minute introduction by the then 75-year-old Hart as he talks about his career and the "glories of the old west." "Tumbleweeds" was Hart's last movie.
</item 90>

<item 91>
The Naked Wine Show
Sterling has blogged for and hosted "The Naked Wine Show" since 2008 and has written for the show in Canada's "National Post" newspaper about her travels to
wine destinations like France's Blois and Chaumont.
</item 91>

<item 92>
List of Little House on the Prairie characters
Name Seasons No. of episodes Portrayer Character summary Almanzo Wilder 6 -- 9 65 Dean Butler Farmer; Laura's husband (season 7); Rose's father; Nicknamed
``Manly ''by Laura Adam Kendall 4 -- 8 35 Linwood Boomer Teacher of the blind; Mary's husband (season 5) Adam Kendall Jr. 6 Unknown Adam and Mary's son; dies in
fire with Alice Garvey Jenny Wilder 9 18 Shannen Doherty Almanzo's niece, whom he gets custody of after his brother / her father Royal dies Rose Wilder 8 -- 9
17 Jennifer and Michele Steffin Almanzo and Laura's daughter Eliza Jane Wilder 6 -- 8 14 Lucy Lee Flippin Teacher; Almanzo's older sister
</item 92>

<item 93>
The Feminine Mystique
The Feminine Mystique is a book written by Betty Friedan which is widely credited with sparking the beginning of second - wave feminism in the United States. It
was published on February 19, 1963 by W.W. Norton.
</item 93>

<item 94>
Riders of the Purple Sage (1996 film)
Riders of the Purple Sage is a 1996 TV-movie based on the Western novel by Zane Grey, directed by Charles Haid, adapted by Gil Dennis, and starring Ed Harris as
Lassiter and Amy Madigan as Jane Withersteen. This TNT Original Production is the fifth screen adaptation of Grey's novel across an eight-decade span.
</item 94>

<item 95>
Testament of Youth
Testament of Youth is the first instalment, covering 1900–1925, in the memoir of Vera Brittain (1893–1970). It was published in 1933. Brittain's memoir
continues with "Testament of Experience", published in 1957, and encompassing the years 1925–1950. Between these two books comes "Testament of Friendship"
(published in 1940), which is essentially a memoir of Brittain's close colleague and friend Winifred Holtby. A final segment of memoir, to be called "Testament
of Faith" or "Testament of Time", was planned by Brittain but remained unfinished at her death.
</item 95>

<item 96>
Her Mother's Hope
Her Mother's Hope is a fictional romance novel written by Francine Rivers in 2010. The novel made the New York Time's Best Sellers List in April 2010.
</item 96>

<item 97>
Oodgeroo Noonuccal
She wrote many books, beginning with We Are Going (1964), the first book to be published by an Aboriginal woman. The title poem concludes:
</item 97>

<item 98>
The Jade Pussycat
The Jade Pussycat is a 1977 pornographic film starring John Holmes. The plot of the film focuses on the search for a priceless jade carving from 13th century
China known as "The Jade Pussycat". The character of "Johnny Wadd" is sent to find the Jade Pussycat and find the thieves who stole the item from a museum in
Japan. During the search, Mr. Wadd is met by many lustful women. The film is set mainly in San Francisco's Chinatown.
</item 98>

<item 99>
The Book of Bond
The Book of Bond or, Every Man His Own 007 is a book by Kingsley Amis which was first published by Jonathan Cape in 1965. For this work, Amis used the pseudonym
Lt.-Col. William ("Bill") Tanner. In Ian Fleming's James Bond novels, Bill Tanner is M's chief of staff and a recurring character throughout the series.
</item 99>

<item 100>
Ruby Loftus Screwing a Breech Ring
Ruby Loftus Screwing a Breech Ring is a 1943 painting by the British painter Laura Knight depicting a young woman, Ruby Loftus (1921–2004), working at an
industrial lathe as part of the British war effort in World War II. The painting was commissioned by the War Artists' Advisory Committee (WAAC), and is now part
of the Imperial War Museum's art collection. The painting brought instant fame to Loftus, and has been likened to the American figure of "Rosie the Riveter".
</item 100>
=== END ITEM id=dc09acaaf513b6a9 ===

=== ITEM id=ee80faffcdea8625 ===
Gold sentences and facts:
Sentence 0: The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
  Fact 0.0: The Messenger is a 2002 novel by Markus Zusak.
  Fact 0.1: The Messenger won the 2003 Children's Book Council of Australia Book of the Year Award.
Sentence 1: Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not participate in the 1952 Games.
  Fact 1.0: Thirty nations sent competitors to a Winter Games.
  Fact 1.1: The Winter Games with thirty nations had the highest number of participants at a Winter Games.
  Fact 1.2: New Zealand took part in the Winter Olympic Games for the first time.
  Fact 1.3: Portugal took part in the Winter Olympic Games for the first time.
  Fact 1.4: Australia returned to the Winter Olympic Games after a 16-year absence.
  Fact 1.5: Germany returned to the Winter Olympic Games after a 16-year absence.
  Fact 1.6: Japan returned to the Winter Olympic Games after a 16-year absence.
  Fact 1.7: South Korea competed in 1948 but did not participate in the 1952 Games.
  Fact 1.8: Liechtenstein competed in 1948 but did not participate in the 1952 Games.
  Fact 1.9: Turkey competed in 1948 but did not participate in the 1952 Games.
Sentence 2: The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
  Fact 2.0: The Book Thief is a 2013 World War II war drama film.
  Fact 2.1: The Book Thief was directed by Brian Percival.
  Fact 2.2: The Book Thief stars Geoffrey Rush, Emily Watson, and Sophie Nelisse.
  Fact 2.3: The Book Thief film is based on the 2005 novel The Book Thief.
  Fact 2.4: The 2005 novel The Book Thief was written by Markus Zusak.
  Fact 2.5: The Book Thief film was adapted by Michael Petroni.
  Fact 2.6: The film is about a young girl living with her adoptive German family during the Nazi era.
  Fact 2.7: The young girl is taught to read by her kind-hearted foster father.
  Fact 2.8: The young girl begins borrowing books.
  Fact 2.9: The young girl shares the borrowed books with the Jewish refugee sheltered by her foster parents in their home.
  Fact 2.10: The film features a musical score by Oscar-winning composer John Williams.
Sentence 3: There was also a strong sentimental link between the former British colony and the United Kingdom, with many seeing Britain as the ``mother country ''or`` Home''. The New Zealand Prime Minister of the time Michael Joseph Savage summed this up at the outbreak of war with a broadcast on 5 September (largely written by the Solicitor - General Henry Cornish) that became a popular cry in New Zealand during the war:
  Fact 3.0: There was a strong sentimental link between the former British colony and the United Kingdom.
  Fact 3.1: Many people saw Britain as the 'mother country' or 'Home'.
  Fact 3.2: Michael Joseph Savage was the New Zealand Prime Minister of the time.
  Fact 3.3: Michael Joseph Savage summed up the sentimental link at the outbreak of war with a broadcast on 5 September.
  Fact 3.4: The broadcast was largely written by Solicitor-General Henry Cornish.
  Fact 3.5: The broadcast became a popular cry in New Zealand during the war.

Retrieved items:
<item 1>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 1>

<item 2>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 2>

<item 3>
The Book Thief (film)
The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based
on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during
the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered
by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
</item 3>

<item 4>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 4>

<item 5>
Southern Europe
The Nazi regime under Adolf Hitler came to power in 1933, and along with Mussolini's Italy sought to gain control of the continent by the Second World War.
Following the Allied victory in the Second World War, Europe was divided by the Iron Curtain. The countries in Southeastern Europe were dominated by the Soviet
Union and became communist states. The major non-communist Southern European countries joined a US-led military alliance (NATO) and formed the European Economic
Community amongst themselves. The countries in the Soviet sphere of influence joined the military alliance known as the Warsaw Pact and the economic bloc called
Comecon. Yugoslavia was neutal.
</item 5>

<item 6>
Art theft and looting during World War II
Art theft and looting occurred on a massive scale during World War II. It originated with the policies of the Axis countries, primarily Nazi Germany and Japan,
which systematically looted occupied territories. Near the end of the war the Soviet Union, in turn, began looting reclaimed and occupied territories. "The
grand scale of looted artwork by the Nazis has resulted in the loss of many pieces being scattered across the world." (Minyard, 2007)
</item 6>

<item 7>
Great power
When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since
1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the
United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred
as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as
the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along
with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
</item 7>

<item 8>
Greece
Greece was eventually occupied by the Nazis who proceeded to administer Athens and Thessaloniki, while other regions of the country were given to Nazi Germany's
partners, Fascist Italy and Bulgaria. The occupation brought about terrible hardships for the Greek civilian population. Over 100,000 civilians died of
starvation during the winter of 1941–1942, tens of thousands more died because of reprisals by Nazis and collaborators, the country's economy was ruined and the
great majority of Greek Jews were deported and murdered in Nazi concentration camps. The Greek Resistance, one of the most effective resistance movements in
Europe fought vehemently against the Nazis and their collaborators. The German occupiers committed numerous atrocities, mass executions, and wholesale slaughter
of civilians and destruction of towns and villages in reprisals. In the course of the concerted anti-guerrilla campaign, hundreds of villages were
systematically torched and almost 1,000,000 Greeks left homeless. In total, the Germans executed some 21,000 Greeks, the Bulgarians 40,000 and the Italians
9,000.
</item 8>

<item 9>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 9>

<item 10>
Military history of New Zealand during World War II
There was also a strong sentimental link between the former British colony and the United Kingdom, with many seeing Britain as the ``mother country ''or``
Home''. The New Zealand Prime Minister of the time Michael Joseph Savage summed this up at the outbreak of war with a broadcast on 5 September (largely written
by the Solicitor - General Henry Cornish) that became a popular cry in New Zealand during the war:
</item 10>
=== END ITEM id=ee80faffcdea8625 ===
