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

This file has 3 items.

=== ITEM id=6fae1bbabfed4a28 ===
Gold sentences and facts:
Sentence 0: Dorian Gray is the main character of the novel "The Picture of Dorian Gray" (1890) by Oscar Wilde.
  Fact 0.0: Dorian Gray is the main character of the novel The Picture of Dorian Gray.
  Fact 0.1: The Picture of Dorian Gray was published in 1890.
  Fact 0.2: The Picture of Dorian Gray was written by Oscar Wilde.
Sentence 1: The Picture of Dorian Gray is a philosophical novel by Oscar Wilde, first published complete in the July 1890 issue of "Lippincott's Monthly Magazine".
  Fact 1.0: The Picture of Dorian Gray is a philosophical novel.
  Fact 1.1: The Picture of Dorian Gray was written by Oscar Wilde.
  Fact 1.2: The Picture of Dorian Gray was first published complete.
  Fact 1.3: The Picture of Dorian Gray was first published complete in the July 1890 issue of Lippincott's Monthly Magazine.
Sentence 2:  The magazine's editor feared the story was indecent, and without Wilde's knowledge, deleted roughly five hundred words before publication.
  Fact 2.0: The editor of Lippincott's Monthly Magazine feared the story was indecent.
  Fact 2.1: The editor of Lippincott's Monthly Magazine, without Wilde's knowledge, deleted roughly five hundred words before publication.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
A Predicament
"A Predicament" is a humorous short story by Edgar Allan Poe, usually combined with its companion piece "How to Write a Blackwood Article."

 It was originally titled "The Scythe of Time".

 The paired stories parody the Gothic sensation tale, popular in England and America since the early 19th century.
</item 2>

<item 3>
The Philip K. Dick Reader
The Philip K. Dick Reader is a collection of science fiction stories by American writer Philip K. Dick.

 It was first published by Citadel Twilight in 1997.

 Many of the stories had originally appeared in the magazines "If", "Science Fiction Adventures", "Science Fiction Stories", "Orbit", "Fantasy and Science
Fiction", "Imagination", "Future", "Galaxy Science Fiction", "Beyond Fantasy Fiction", "Satellite", "Imaginative Tales", "Fantastic Universe" and "Space Science
Fiction".

 It is identical in content and order to the edition of volume 3 of the Collected Stories of Philip K. Dick produced by the same publisher apart from the
substitution of three stories in positions 21-23 of 24 and the omission of the end notes in the Collected Stories edition.

 At press time, stories 21 and 24 had already been made into successful movie adaptations and stories 22 and 23 had been optioned.
</item 3>

<item 4>
Adjustment Team
"Adjustment Team" is a science fiction short story by American writer Philip K. Dick.

 It was first published in "Orbit Science Fiction" (September–October 1954, No. 4) with illustration by Faragasso.

 It was later reprinted in "The Sands of Mars and Other Stories" (Australian) in 1958, "The Book of Philip K. Dick" in 1973, "The Turning Wheel and Other
Stories" (United Kingdom) in 1977, "The Collected Stories of Philip K. Dick" in 1987 (Underwood–Miller), 1988 (Gollancz, United Kingdom), 1990 (Citadel
Twilight, United States), "Selected Stories of Philip K. Dick" in 2002 and in "The Early Work of Philip K. Dick, Volume One: The Variable Man & Other Stories"
in 2009.
</item 4>

<item 5>
Lucrezia Borgia (play)
Lucrezia Borgia (French: "Lucrèce Borgia" ) is an 1833 play by the French writer Victor Hugo.

 It is a historical work portraying the Renaissance-era Italian aristocrat Lucrezia Borgia.

 The play (along with "Angelo, Tyrant of Padua") is believed to have been a major influence on Oscar Wilde's "The Duchess of Padua" (1891).
</item 5>

<item 6>
The Picture of Dorian Gray (1945 film)
The Picture of Dorian Gray is a 1945 American horror-drama film based on Oscar Wilde's 1890 novel of the same name.

 Released in March 1945 by Metro-Goldwyn-Mayer, the film is directed by Albert Lewin and stars George Sanders as Lord Henry Wotton and Hurd Hatfield as Dorian
Gray.

 Shot primarily in black-and-white, the film features four inserts in 3-strip Technicolor of Dorian's portrait as a special effect (the first two of his
portrait's original state, and the second two after a major period of degeneration).
</item 6>

<item 7>
Dorian Gray (disambiguation)
Dorian Gray is the main character of the novel "The Picture of Dorian Gray" (1890) by Oscar Wilde.
</item 7>

<item 8>
The Picture of Dorian Gray (1910 film)
The Picture of Dorian Gray (1910), a.k.a. Dorian Grays Portræt, is a Danish silent film based on the novel "The Picture of Dorian Gray" by Oscar Wilde.
</item 8>

<item 9>
Gate of Ivory, Gate of Horn
Gate of Ivory, Gate of Horn is a fantasy novel by British author Robert Holdstock.

 It was originally published in the United States in 1997 (and in the United Kingdom under the title "Gate of Ivory" in 1998.)

 The story is a prequel to "Mythago Wood" and explores Christian Huxley's quest into Ryhope Wood and the apparent suicide of his mother, Jennifer Huxley.

 The title of the book refers to the gates of horn and ivory described in both Homer's "Odyssey" and Virgil's "Aeneid".
</item 9>

<item 10>
The Chinese Agent
The Chinese Agent (1970) is a comic novel by Michael Moorcock.

 It is a revision of "Somewhere in the Night", which Moorcock published in 1966 under the pseudonym Bill Barclay.

 Although Moorcock is best known as the author of fantasy fiction and science fiction-based parables such as "Behold the Man" and "The Dancers at the End of
Time", here he writes a light-hearted caper that parodies the spy novel genre.
</item 10>

<item 11>
Seduction of the Minotaur
Seduction of the Minotaur is an autobiographical novel by the mixed nationality writer Anaïs Nin, the last part of her "Cities of the Interior" sequence.

 It is about a woman named Lillian, and her self-psychoanalysis.

 The setting is taken from Anaïs' diary account of her first trip to Acapulco in 1947, and the novel repeats much of the first part of "The Diary of Anaïs Nin"
volume V.

 Since the author was concerned with psychology rather than physical adventure, there is actually less violence in the novel than in the diary account.

 The exception is that the doctor allows himself to be shot because he is loved only as a doctor and never as a man, perhaps patterned after her understanding
of Otto Rank's death.
</item 11>

<item 12>
The Blue Lagoon (novel)
The Blue Lagoon is a romance novel written by Henry De Vere Stacpoole and was first published by T. Fisher Unwin in 1908.

 It is the first novel of the "Blue Lagoon" trilogy, which also includes "The Garden of God" (1923) and "The Gates of Morning" (1925).

 The novel has inspired several film adaptations, most notably "The Blue Lagoon" starring Brooke Shields as Emmeline and Christopher Atkins as Richard ("Dicky"
in the book).
</item 12>

<item 13>
Dorian Gray (1970 film)
Dorian Gray (Italian: "Il dio chiamato Dorian") aka "The Sins of Dorian Gray" is a 1970 movie adaptation of Oscar Wilde's novel "The Picture of Dorian Gray"
starring Helmut Berger.

 The Italian title translates as "A God Called Dorian".
</item 13>

<item 14>
The Picture of Dorian Gray
The Picture of Dorian Gray is a philosophical novel by Oscar Wilde, first published complete in the July 1890 issue of "Lippincott's Monthly Magazine".

 The magazine's editor feared the story was indecent, and without Wilde's knowledge, deleted roughly five hundred words before publication.

 Despite that censorship, "The Picture of Dorian Gray" offended the moral sensibilities of British book reviewers, some of whom said that Oscar Wilde merited
prosecution for violating the laws guarding the public morality.

 In response, Wilde aggressively defended his novel and art in correspondence with the British press, although he personally made excisions of some of the most
controversial material when revising and lengthening the story for book publication the following year.
</item 14>

<item 15>
A Portrait of Dorian Gray
A Portrait of Dorian Gray (2005) is the fashion designer and photographer Karl Lagerfeld's rendition of Oscar Wilde's novel "The Picture of Dorian Gray" (1891)
in photography.

 The models, Larry Scott and Eva Herzigová, star as Mr. and Mrs. Dorian Gray.
</item 15>

<item 16>
Incest: From a Journal of Love
Incest: From a Journal of Love: The Unexpurgated Diary of Anaïs Nin (1932–1934) is a 1992 non-fiction book by Anaïs Nin.

 It is a continuation of the diary entries first published in "Henry and June: From the Unexpurgated Diary of Anaïs Nin".

 It features Nin's relationships with writer Henry Miller, his wife June Miller, the psychoanalyst Otto Rank, her father Joaquín Nin, and her husband Hugh
Parker Guiler.

 She also copied some of her correspondence with these people into her diary.

 Much of this book was written in English, although those of her letters which were originally written in French and Spanish were translated.

 Most of this diary takes place in France, particularly Clichy, Paris and Louveciennes.
</item 16>

<item 17>
El retrato de Dorian Gray
The Picture of Dorian Gray ("El retrato de Dorian Gray"), is a Mexican telenovela, based on "The Picture of Dorian Gray", the novel written by Oscar Wilde.

 The main character is the handsome young man called Dorian Gray (played by late Enrique Álvarez Félix).

 This telenovela was made in 1969.
</item 17>

<item 18>
Dorian Gray (character)
Dorian Gray is the main character in Oscar Wilde's novel The Picture of Dorian Gray.

 Dorian Gray is a handsome, susceptible, wealthy young Victorian gentleman.

 He falls in love with and devotes himself to Sibyl Vane.

 Dorian has two friends, Basil and Henry.

 Basil is an artist who draws a portrait of Dorian that emphasizes his youthful, noble, and natural beauty.

 Henry is a friend who has a cynical nature and who shares various thoughts with Dorian.
</item 18>

<item 19>
Decadent movement
The Decadent Movement was a late 19th-century artistic and literary movement, centered in Western Europe, that followed an aesthetic ideology of excess and
artificiality.

 The visual artist Félicien Rops's body of work and Joris-Karl Huysmans's novel "Against Nature" (1884) are considered the prime examples of the decadent
movement.

 It first flourished in France and then spread throughout Europe and to the United States.

 The movement was characterized by self-disgust, sickness at the world, general skepticism, delight in perversion and employment of crude humor and a belief in
the superiority of human creativity over logic and the natural world.
</item 19>

<item 20>
The Picture of Dorian Gray (1917 film)
The Picture of Dorian Gray (German: Das Bildnis des Dorian Gray) is a 1917 German silent fantasy film directed by Richard Oswald and starring Bernd Aldor, Ernst
Pittschau, and Ernst Ludwig.

 The film is based on the novel "The Picture of Dorian Gray" by Oscar Wilde.
</item 20>
=== END ITEM id=6fae1bbabfed4a28 ===

=== ITEM id=54284809d11aa1d3 ===
Gold sentences and facts:
Sentence 0: India and Pakistan acquired independence in 1947 , but Governors - General continued to be appointed over each nation until republican constitutions were written . Louis Mountbatten , 1st Earl Mountbatten of Burma remained Governor - General of India for some time after independence , but the two nations were otherwise headed by native Governors - General . India became a secular republic in 1950 ; Pakistan became an Islamic one in 1956 .
  Fact 0.0: India and Pakistan gained independence in 1947.
  Fact 0.1: Governors-General continued to be appointed over each nation after 1947 until republican constitutions were written.
  Fact 0.2: Louis Mountbatten, 1st Earl Mountbatten of Burma, remained Governor-General of India for some time after independence.
  Fact 0.3: The two nations were otherwise headed by native Governors-General.
  Fact 0.4: India became a secular republic in 1950.
  Fact 0.5: Pakistan became an Islamic republic in 1956.

Retrieved items:
<item 1>
Governor-General of India
Hindustan Times . 20 July 2011 . Archived from the original on 17 July 2012 . Jump up ^ Queen Victoria 's Proclamation Jump up ^ H. Verney Lovett , `` The
Indian Governments , 1858 -- 1918 '' , The Cambridge History of the British Empire , Volume V : The Indian Empire , 1858 -- 1918 ( Cambridge University Press ,
1932 ) , p. 226 . Jump up ^ Arnold P. Kaminsky , The India Office , 1880 -- 1910 ( Greenwood Press , 1986 ) , p. 126 . Association of Commonwealth Archivists
and Record Managers ( 1999 ) `` Government Buildings -- India '' Forrest , G.W.
</item 1>

<item 2>
Governor-General of India
The Act also granted legislative powers to the Governor - General and Council . After 1858 , the Governor - General ( now usually known as the Viceroy )
functioned as the chief administrator of India and as the Sovereign 's representative . India was divided into numerous provinces , each under the head of a
Governor , Lieutenant Governor or Chief Commissioner or Administrator . Governors were appointed by the British Government , to whom they were directly
responsible ; Lieutenant Governors , Chief Commissioners , and Administrators , however , were appointed by and were subordinate to the Viceroy . The Viceroy
also oversaw the most powerful princely rulers : the Nizam of Hyderabad , the Maharaja of Mysore , the Maharaja ( Scindia ) of Gwalior , the Maharaja of Jammu
and Kashmir and the Gaekwad ( Gaekwar ) Maharaja of Baroda . The remaining princely rulers were overseen either by the Rajputana Agency and Central India Agency
, which were headed by representatives of the Viceroy , or by provincial authorities .
</item 2>

<item 3>
Governor-General of India
The five individuals appointed by the Sovereign or the Indian Secretary headed the executive departments , while those appointed by the Viceroy debated and
voted on legislation . In 1919 , an Indian legislature , consisting of a Council of State and a Legislative Assembly , took over the legislative functions of
the Viceroy 's Council . The Viceroy nonetheless retained significant power over legislation . He could authorise the expenditure of money without the
Legislature 's consent for `` ecclesiastical , political ( and ) defense '' purposes , and for any purpose during `` emergencies . '' He was permitted to veto ,
or even stop debate on , any bill . If he recommended the passage of a bill , but only one chamber cooperated , he could declare the bill passed over the
objections of the other chamber . The Legislature had no authority over foreign affairs and defence . The President of the Council of State was appointed by the
Viceroy ; the Legislative Assembly elected its President , but the election required the Viceroy 's approval . Style and title ( edit ) Until 1833 , the title
of the position was `` Governor - General of Bengal '' .
</item 3>

<item 4>
Governor-General of India
Governor - General of India - Wikipedia Governor - General of India Jump to : navigation , search This article is about the position of Governor - General of
India . For individual Governor - Generals , see List of governors - general of India . Viceroy and Governor - General of India Standard of the Governor -
General Louis Mountbatten , the last Viceroy of India & the first Governor - General during the dominion period Style His Excellency Residence Viceroy 's House
Appointer East India Company ( to 1858 ) Monarch of India ( from 1858 ) Formation 20 October 1774 First holder Warren Hastings Final holder Chakravarthi
Rajagopalachari Abolished 26 January 1950 The Governor - General of India ( or , from 1858 to 1947 , officially the Viceroy and Governor - General of India ,
commonly shortened to Viceroy of India ) was originally the head of the British administration in India and , later , after Indian independence in 1947 , the
representative of the Indian head of state . The office was created in 1773 , with the title of Governor - General of the Presidency of Fort William .
</item 4>

<item 5>
Governor-General of India
Most Governors - General and Viceroys were peers . Frequently , a Viceroy who was already a peer would be granted a peerage of higher rank , as with the
granting of a marquessate to Lord Reading and an earldom and later a marquessate to Freeman Freeman - Thomas . Of those Viceroys who were not peers , Sir John
Shore was a baronet , and Lord William Bentinck was entitled to the courtesy title ' Lord ' because he was the son of a Duke . Only the first and last Governors
- General -- Warren Hastings and Chakravarti Rajagopalachari -- as well as some provisional Governors - General , had no honorific titles at all . Flag ( edit )
Flag of the Governor General of India ( 1947 -- 50 ) From around 1885 , the Viceroy of India was allowed to fly a Union Flag augmented in the centre with the '
Star of India ' surmounted by a Crown . This flag was not the Viceroy 's personal flag ; it was also used by Governors , Lieutenant Governors , Chief
Commissioners and other British officers in India .
</item 5>

<item 6>
Governor-General of India
, CIE , ( editor ) ( 1910 ) Selections from the State Papers of the Governors - General of India ; Warren Hastings ( 2 vols ) , Oxford : Blackwell 's
Encyclopædia Britannica ( `` British Empire '' and `` Viceroy '' ) , London : Cambridge University Press , 1911 , 11th edition , James , Lawrence ( 1997 ) Raj :
the Making and Unmaking of British India London : Little , Brown & Company ISBN 0 - 316 - 64072 - 7 Keith , A.B. ( editor ) ( 1922 ) Speeches and Documents on
Indian Policy , 1750 -- 1921 , London : Oxford University Press Oldenburg , P. ( 2004 ) . `` India . '' Microsoft Encarta Online Encyclopedia . ( Archived 2009
- 10 - 31 ) mountbattenofburma.com -- Tribute & Memorial website to Louis , 1st Earl Mountbatten of Burma Further Reading ( edit ) Wikimedia Commons has media
related to Governors - General of India . Arnold , Sir Edwin ( 1865 ) .
</item 6>

<item 7>
Governor-General of India
The Chamber of Princes was an institution established in 1920 by a Royal Proclamation of King - Emperor George V to provide a forum in which the princely rulers
could voice their needs and aspirations to the government . The chamber usually met only once a year , with the Viceroy presiding , but it appointed a Standing
Committee , which met more often . Upon independence in August 1947 , the title of Viceroy was abolished . The representative of the British Sovereign became
known once again as the Governor - General . C. Rajagopalachari became the only Indian Governor - General . However , once India acquired independence , the
Governor - General 's role became almost entirely ceremonial , with power being exercised on a day - to - day basis by the Indian cabinet . After the nation
became a republic in 1950 , the President of India continued to perform the same functions .
</item 7>

<item 8>
Governor-General of India
He was referred to as ' His Excellency ' and addressed as ' Your Excellency ' . From 1858 to 1947 , the Governor - General was known as the Viceroy of India (
from the French roi , meaning ' king ' ) , and wives of Viceroys were known as Vicereines ( from the French reine , meaning ' queen ' ) . The Vicereine was
referred to as ' Her Excellency ' and was also addressed as ' Your Excellency ' . Neither title was employed while the Sovereign was in India . However , the
only reigning British Sovereign to visit India during the period of British rule was King George V , who accompanied by his consort Queen Mary attended the
Delhi Durbar in 1911 . When the Order of the Star of India was founded in 1861 , the Viceroy was made its Grand Master ex officio . The Viceroy was also made
the ex officio Grand Master of the Order of the Indian Empire upon its foundation in 1877 . Most Governors - General and Viceroys were peers .
</item 8>

<item 9>
Governor-General of India
Council ( edit ) Main articles : Council of India and Viceroy 's Executive Council The Viceregal Lodge in Simla , built in 1888 , was the summer residence of
the Viceroy of India Viceregal Lodge , Delhi , where Viceroy Lord Hardinge stayed ( 1912 -- 31 ) , now the main building of the University of Delhi The Governor
- General was always advised by a Council on the exercise of his legislative and executive powers . The Governor - General , while exercising many functions ,
was referred to as the `` Governor - General in Council . '' The Regulating Act 1773 provided for the election of four counsellors by the East India Company 's
Court of Directors . The Governor - General had a vote along with the counsellors , but he also had an additional vote to break ties . The decision of the
Council was binding on the Governor - General . In 1784 , the Council was reduced to three members ; the Governor - General continued to have both an ordinary
vote and a casting vote . In 1786 , the power of the Governor - General was increased even further , as Council decisions ceased to be binding .
</item 9>

<item 10>
Governor-General of India
The officer had direct control only over Fort William , but supervised other British East India Company officials in India . Complete authority over all of
British India was granted in 1833 , and the official came to be known as the `` Governor - General of India '' . In 1858 , the territories of the East India
Company came under the direct control of the British government ; see British Raj . The governor - general ( now also the viceroy ) headed the central
government of India , which administered the provinces of British India , including the Punjab , Bengal , Bombay , Madras , the United Provinces , and others .
However , much of India was not ruled directly by the British government ; outside the provinces of British India , there were hundreds of nominally sovereign
princely states or `` native states '' , whose relationship was not with the British government , but directly with the monarch . To reflect the governor -
general 's role as the representative of the monarch to the feudal rulers of the princely states , from 1858 the term Viceroy and Governor - General of India (
known in short as the Viceroy of India ) was applied to him .
</item 10>

<item 11>
Governor-General of India
The first Governor - General of British India was Warren Hastings , and the first Governor - General of independent India was Louis Mountbatten . Contents (
hide ) 1 History 2 Functions 3 Council 4 Style and title 5 Flag 6 Residence 7 Insignia 8 See also 9 References 10 Further reading History ( edit ) Warren
Hastings , the first Governor - General of Fort William from 1773 to 1785 . Many parts of the Indian subcontinent were governed by the East India Company ,
which nominally acted as the agent of the Mughal Emperor . In 1773 , motivated by corruption in the Company , the British government assumed partial control
over the governance of India with the passage of the Regulating Act of 1773 . A Governor - General and Supreme Council of Bengal were appointed to rule over the
Presidency of Fort William in Bengal . The first Governor - General and Council were named in the Act . The Charter Act 1833 replaced the Governor - General and
Council of Fort William with the Governor - General and Council of India .
</item 11>

<item 12>
Governor-General of India
The Charter Act 1833 made further changes to the structure of the Council . The Act was the first law to distinguish between the executive and legislative
responsibilities of the Governor - General . As provided under the Act , there were to be four members of the Council elected by the Court of Directors . The
first three members were permitted to participate on all occasions , but the fourth member was only allowed to sit and vote when legislation was being debated .
In 1858 , the Court of Directors ceased to have the power to elect members of the Council . Instead , the one member who had a vote only on legislative
questions came to be appointed by the Sovereign , and the other three members by the Secretary of State for India . The Indian Councils Act 1861 made several
changes to the Council 's composition . Three members were to be appointed by the Secretary of State for India , and two by the Sovereign . ( The power to
appoint all five members passed to the Crown in 1869 ) . The Viceroy was empowered to appoint an additional six to twelve members ( changed to ten to sixteen in
1892 , and to sixty in 1909 ) .
</item 12>

<item 13>
Governor-General of India
The title of viceroy was abandoned when British India split into the two independent dominions of India and Pakistan , but the office of governor - general
continued to exist in each country separately -- until they adopted republican constitutions in 1950 and 1956 , respectively . Until 1858 , the governor -
general was selected by the Court of Directors of the East India Company , to whom he was responsible . Thereafter , he was appointed by the sovereign on the
advice of the British government ; the Secretary of State for India , a member of the UK Cabinet , was responsible for instructing him on the exercise of his
powers . After 1947 , the sovereign continued to appoint the governor - general , but did so on the advice of the Indian government . Governors - General served
at the pleasure of the sovereign , though the practice was to have them serve five - year terms . Governors - General could have their commission rescinded ;
and if one was removed , or left , a provisional governor - general was sometimes appointed until a new holder of the office could be chosen .
</item 13>

<item 14>
Governor-General of India
Lord Mountbatten addressing the Chamber of Princes as Crown Representative in the 1940s The Governor - General originally had power only over the Presidency of
Fort William in Bengal . The Regulating Act , however , granted them additional powers relating to foreign affairs and defence . The other Presidencies of the
East India Company ( Madras , Bombay and Bencoolen ) were not allowed to declare war on or make peace with an Indian prince without receiving the prior approval
of the Governor - General and Council of Fort William . The powers of the Governor - General , in respect of foreign affairs , were increased by the India Act
1784 . The Act provided that the other Governors under the East India Company could not declare war , make peace or conclude a treaty with an Indian prince
unless expressly directed to do so by the Governor - General or by the Company 's Court of Directors . While the Governor - General thus became the controller
of foreign policy in India , he was not the explicit head of British India . That status came only with the Charter Act 1833 , which granted him ``
superintendence , direction and control of the whole civil and military Government '' of all of British India .
</item 14>

<item 15>
Governor-General of India
Throughout the British administration , Governors - General retreated to the Viceregal Lodge ( Rashtrapati Niwas ) at Shimla each summer to escape the heat ,
and the government of India moved with them . The Viceregal Lodge now houses the Indian Institute of Advanced Study . Insignia ( edit ) See also : Star of India
( flag ) Badge of the Governor - General ( 1885 -- 1947 ) Standard of the Governor - General ( 1885 -- 1947 ) Standard of the Governor - General ( 1947 -- 50 )
See also ( edit ) India portal Pakistan portal United Kingdom portal Politics portal List of governors - general of India Commander - in - Chief , India British
Empire Emperor of India Indian independence movement Council of India British Raj Secretary of State for India India Office Indian Civil Service Partition of
India History of Bangladesh History of India History of Pakistan References ( edit ) Jump up ^ The term British India is mistakenly used to mean the same as the
British Indian Empire , which included both the provinces and the Native States . Jump up ^ `` Imperial Impressions '' . Hindustan Times . 20 July 2011 .
</item 15>

<item 16>
Governor-General of India
Pp. 298 , ISBN 978 - 0 - 14 - 013836 - 8 . Governors - General of India Governors of the Presidency of Fort William ( 1774 -- 1833 ) Hastings Macpherson
Cornwallis Shore Clarke Mornington Cornwallis Barlow Minto Moira Adam Amherst Bayley Bentinck ...
</item 16>

<item 17>
Governor-General of India
The power to elect the Governor - General was retained by the Court of Directors , but the choice became subject to the Sovereign 's approval . After the Indian
Rebellion of 1857 , the East India Company 's territories in India were put under the direct control of the Sovereign . The Government of India Act 1858 vested
the power to appoint the Governor - General in the Sovereign . The Governor - General , in turn , had the power to appoint all lieutenant governors in India ,
subject to the Sovereign 's approval . India and Pakistan acquired independence in 1947 , but Governors - General continued to be appointed over each nation
until republican constitutions were written . Louis Mountbatten , 1st Earl Mountbatten of Burma remained Governor - General of India for some time after
independence , but the two nations were otherwise headed by native Governors - General . India became a secular republic in 1950 ; Pakistan became an Islamic
one in 1956 . Functions ( edit ) Lord Curzon in his robes as Viceroy of India , a post he held from 1899 to 1905 .
</item 17>

<item 18>
Governor-General of India
The Government of India Act 1833 converted the title into `` Governor - General of India . '' The title `` Viceroy and Governor - General '' was first used in
the queen 's proclamation appointing Viscount Canning in 1858 . It was never conferred by an act of parliament , but was used in warrants of precedence and in
the statutes of knightly orders . In usage , `` viceroy '' is employed where the governor - general 's position as the monarch 's representative is in view .
The viceregal title was not used when the sovereign was present in India . It was meant to indicate new responsibilities , especially ritualistic ones , but it
conferred no new statutory authority . The governor - general regularly used the title in communications with the Imperial Legislative Council , but all
legislation was made only in the name of the Governor - General - in - Council ( or the Government of India ) . The Governor - General was styled Excellency and
enjoyed precedence over all other government officials in India . He was referred to as ' His Excellency ' and addressed as ' Your Excellency ' .
</item 18>

<item 19>
Governor-General of India
.. Governors - General of India ( 1833 -- 1858 ) Bentinck Metcalfe Auckland Ellenborough Bird Hardinge Dalhousie Canning Governors - General and Viceroys of
India ( 1858 -- 1947 ) Canning Elgin Napier Denison Lawrence Mayo Strachey Napier Northbrook Lytton Ripon Dufferin Lansdowne Elgin Curzon Minto Penshurst
Chelmsford Reading Irwin Willingdon Wavell Mountbatten Governors - General of the Union of India ( 1947 -- 1950 ) Mountbatten Rajagopalachari Representatives of
the monarch in Commonwealth realms and Dominions National Counsellors of State United Kingdom Governors - general Antigua and Barbuda Australia Bahamas Barbados
Belize Canada Grenada Jamaica New Zealand Papua New Guinea Saint Kitts and Nevis Saint Lucia Saint Vincent and the Grenadines Solomon Islands Tuvalu
Sub-national Australia Governors New South Wales Queensland South Australia Tasmania Victoria Western Australia Administrator Northern Territory Canada
Lieutenant governors Alberta British Columbia Manitoba New Brunswick Newfoundland Nova Scotia Ontario Prince Edward Island Quebec Saskatchewan Realm of New
Zealand Governor - general Niue ,
</item 19>

<item 20>
Governor-General of India
When at sea , only the Viceroy flew the flag from the mainmast , while other officials flew it from the foremast . From 1947 to 1950 , the Governor - General of
India used a dark blue flag bearing the royal crest ( a lion standing on the Crown ) , beneath which was the word ' India ' in gold majuscules . The same design
is still used by many other Commonwealth Realm Governors - General . This last flag was the personal flag of the Governor - General only . Residence ( edit )
Government House served as the Governor - General 's residence during most of the nineteenth century . The Governor - General of Fort William resided in
Belvedere House , Calcutta , until the early nineteenth century , when Government House was constructed . In 1854 , the Lieutenant Governor of Bengal took up
residence there . Now , the Belvedere Estate houses the National Library of India . Lord Wellesley , who is reputed to have said that ' India should be governed
from a palace , not from a country house ' , constructed a grand mansion , known as Government House , between 1799 and 1803 .
</item 20>
=== END ITEM id=54284809d11aa1d3 ===

=== ITEM id=32c68fbb062773e7 ===
Gold sentences and facts:
Sentence 0:  Obertraun is a popular holiday destination offering activities such as skiing, snowboarding in the winter and mountain biking, swimming and kayaking in the summer.
  Fact 0.0: Obertraun is a popular holiday destination.
  Fact 0.1: Obertraun offers skiing and snowboarding in the winter.
  Fact 0.2: Obertraun offers mountain biking in the summer.
  Fact 0.3: Obertraun offers swimming and kayaking in the summer.
Sentence 1:  The name "Salzkammergut" literally means "Estate of the Salt Chamber" and derives from the Imperial Salt Chamber, the authority charged with running the precious salt mines of the Habsburg Monarchy.
  Fact 1.0: The name 'Salzkammergut' literally means 'Estate of the Salt Chamber'.
  Fact 1.1: The name 'Salzkammergut' derives from the Imperial Salt Chamber.
  Fact 1.2: The Imperial Salt Chamber was the authority charged with running the precious salt mines of the Habsburg Monarchy.

Retrieved items:
<item 1>
Alfred von Arneth
Alfred Ritter von Arneth (10 July 181930 July 1897) was an Austrian historian.

 His principal scholarly work is a ten-volume biography of the Habsburg Empress Maria Theresa, first published in installments from 1863 to 1879 and still
regarded as the standard work on the subject.

 Born at Vienna, he was the son of Joseph Calasanza von Arneth (1791–1863), a well-known historian and archaeologist, who wrote a history of the Austrian Empire
(Vienna, 1827) and several works on numismatics and brother of Doctor Franz Hektor von Arneth (1818–1907).
</item 1>

<item 2>
South Bergish
South Bergish (German: "Südbergische Dialekte ") or Upper Bergish (German: "Oberbergische Dialekte ") is a group of German dialects of the Bergisches Land
Region East of the Rhine and approximately south of the Wupper and north of the Sieg.

 These dialects are part of the Ripuarian group and thus are also called East Ripuarian.

 Ripuarian dialects are also spoken west of the Rhine up to the German border, and in some small areas next to the respective borders in Belgium and in the
Netherlands.

 Ripuarian Bergish dialects belong to the Middle German group, and thus are varieties of High German, where they belong to the northmost ones.

 In the North, they border to the East Bergish and the West Bergish aka Low Bergish language groups, which are part of the Low Franconian group like Dutch.
</item 2>

<item 3>
Crystal Mountain (British Columbia)
Crystal Mountain Resort was a small day-use ski area near West Kelowna, British Columbia, Canada.

 It has two chairlifts and one surface lift: a GMD Mueller doublechair, a Leitner-Poma triplechair, and a Doppelmayr T-bar.

 The ski area has 30 designated groomed runs and the resort also has many different tree trails and some glades.

 Despite the smaller size of the resort, which is considerably smaller than neighbouring resorts such as Big White Ski Resort and Silver Star Mountain Resort,
the mountain is of good size and is a popular destination for both experienced and first-time skiers, snowboarders and snowshoers.

 Despite the lower elevation, the resort receives heavy snowfall each year with many powder days throughout the winter season.

 It was long known as Last Mountain Ski Resort but has since changed its name to Crystal Mountain Resort in 1992.

 Crystal Mountain Resort offers lessons for skiing and snowboarding as well as offering rentals for snowshoeing.

 It has not been in operation since 2014 due to a lift malfunction of the Blue doublechair.
</item 3>

<item 4>
List of Austrian mountain climbers
This is a list of Austrian mountaineers.

 On 5 of the 14 Eight-thousanders Austrians have made the first ascent, more than any other nation can claim.

 Out of the total of 9 Austrian mountaineers who made first ascents of Eight-thousanders, 3 have been members of the Edelweiss Club Salzburg, an association of
mountaineers founded in Salzburg in 1881
</item 4>

<item 5>
Obertraun
Obertraun, Upper Austria is a village in the Salzkammergut, a region in Austria.

 It is located near the Hallstätter See (Hallstatt Lake) and Hoher Dachstein.

 Obertraun is a popular holiday destination offering activities such as skiing, snowboarding in the winter and mountain biking, swimming and kayaking in the
summer.
</item 5>

<item 6>
Maria Theresa thaler
The Maria Theresa thaler (MTT) is a silver bullion coin that has been used in world trade continuously since they were first minted in 1741, at that time using
the then Reichsthaler standard of 9 thalers to the Vienna mark.

 In 1750 the thaler was debased to 10 thalers to the Vienna Mark (a weight approximating half a pound of fine silver).

 The following year the new standard was effectively adopted across the German-speaking world when that standard was accepted formally in the Bavarian monetary
convention.

 It is owing to the date of the Bavarian Monetary convention that many writers erroneously state that the Maria Theresa Thaler was first struck in 1751.

 It was named after Empress Maria Theresa, who ruled Austria, Hungary, and Bohemia from 1740 to 1780.

 The word "thaler" gave rise to "daalder" and "daler", which became "dollar" in English.
</item 6>

<item 7>
South German Offensive
The South German Offensive is the general name of one of the final offensives of World War II in Europe.

 The offensive was led by the Seventh and Third armies of the United States along with the First Army of France.

 Soviet troops linked up with American forces in Czechoslovakia notably in the Battle of Slivice.

 The offensive was made by the US 6th Army Group to protect the US 12th Army Group's right flank and to prevent a German last stand in the Alps.

 However German resistance was much more fierce than in the north, which slowed the 6th Army Group's progress.

 However, by the end of April, many German divisions surrendered without a fight to the advancing American forces to avoid the inevitable destruction.

 The VI Corps of the Seventh Army linked up with the US Fifth Army, which fought through Italy, in the Alps as the Third Army advanced into Austria and
Czechoslovakia, where it linked up with Soviet forces advancing from the east.

 Fighting continued a few days after the Surrender of Germany on 8 May, due to German forces fighting west to surrender to the Americans instead of the Soviets.
</item 7>

<item 8>
Salzkammergut
The Salzkammergut is a resort area located in Austria.

 It stretches from the City of Salzburg eastwards along the Austrian Alpine Foreland and the Northern Limestone Alps to the peaks of the Dachstein Mountains,
spanning the federal states of Upper Austria, Salzburg, and Styria.

 The main river of the region is the Traun, a right tributary of the Danube.

 The name "Salzkammergut" literally means "Estate of the Salt Chamber" and derives from the Imperial Salt Chamber, the authority charged with running the
precious salt mines of the Habsburg Monarchy.

 It is a UNESCO World Heritage Site.
</item 8>

<item 9>
Appenzell Alps
The Appenzell Alps (German: "Appenzeller Alpen" ) are a mountain range in Switzerland on the northern edge of the Alps.

 They extend into the cantons of Appenzell Ausserrhoden, Appenzell Innerrhoden and St. Gallen and are bordered by the Glarus Alps to the west and the Rätikon to
the south-east.
</item 9>

<item 10>
Soviet Unterzoegersdorf
Soviet Unterzoegersdorf (German: "Sowjet-Unterzögersdorf" ) is a fictitious country created by the art/technology/theory group monochrom.

 It is the "last existing appanage republic of the USSR", located inside the Republic of Austria.

 Unterzögersdorf is partially based on an existing village well-known to Johannes Grenzfurthner, the creator of the concept.

 As a kid and teenager, Grenzfurthner spent a lot of time at his grandparents' farm in the small village of Unterzögersdorf (a cadastral municipality of
Stockerau).

 His grandparents' stories about the Naziism, WWII and the Soviet occupation in allied-occupied Austria (1945-1955) form the inspirational basis of the
long-term project "Soviet Unterzoegersdorf".
</item 10>

<item 11>
Degagna
A Degagna is a public statutory corporation of territorial division in Switzerland.

 It is characteristic of the Leventina valley in the Canton of Ticino.

 It is a smaller division of a "Vicinanza" and is currently treated as the same as a "patriziato" under Swiss law.

 It began as church-territorial unit, was transformed over time due to economic changes.

 The "Degagna" owns common property, such as pastures, meadows and woods.

 Its members have in common certain rights in the territory owned.

 In the past, the "Degagna" was also in charge of maintenance of roads touching the area of common property.

 It was ruled by a consul, who was elected by a meeting of "degagnesi".

 Under the direction of the consul, the representatives of the "Degagna" are sent to the executive group over the "Vicinanza".
</item 11>

<item 12>
Upper Saxon German
Upper Saxon (German: "Obersächsisch" ) is an East Central German dialect spoken in much of the modern German State of Saxony and in the adjacent parts of
Saxony-Anhalt and Thuringia.

 Though colloquially called "Saxon" ("Sächsisch" ), it is not to be confused with the Low Saxon dialect group in Northern Germany.

 Upper Saxon is closely linked to the Thuringian dialect spoken in the adjacent areas to the west.
</item 12>

<item 13>
Duchy of Bernstadt
The Duchy of Bernstadt (German: "Herzogtum Bernstadt" , Polish: "Księstwo bierutowskie" , ) was a Silesian duchy centred on the city of Bernstadt (present-day
Bierutów) in Lower Silesia (now in Poland) and formed by separation from the Duchy of Oels (Oleśnica).

 It was first ruled by the Silesian Piasts dynasty, until its extinction in 1492.

 In 1495 it and the Duchy of Oels passed to the Dukes of Münsterberg, who came from the House of Poděbrady.

 In 1647 the Duchy of Bernstadt passed by marriage to the Dukes of Württemberg.
</item 13>

<item 14>
Appenzeller cheese
Appenzeller cheese is a hard cow's-milk cheese produced in the Appenzell region of northeast Switzerland.

 A herbal brine, sometimes incorporating wine or cider, is applied to the wheels of cheese while they cure, which flavors and preserves the cheese while
promoting the formation of a rind.
</item 14>

<item 15>
Aspen/Snowmass
Aspen Snowmass is a winter resort complex located in Pitkin County in western Colorado in the United States.

 Owned and operated by the Aspen Skiing Company it comprises four skiing/snowboarding areas on four adjacent mountains in the vicinity of the towns of Aspen and
Snowmass Village.

 The four areas collectively form one of the most famous winter resorts in the world and are annually the destination for visitors from all over the world.
</item 15>

<item 16>
Operetta (film)
Operetta (German: Operette) is a 1940 musical film directed by Willi Forst and starring Forst, Maria Holst and Dora Komar.

 The film was made by Wien-Film, a Vienna-based company set up after Austria had been incorporated into Greater Germany following the 1938 Anschluss.

 It is the first film in director Willi Forst's "Viennese Trilogy" followed by "Vienna Blood" (1942) and "Viennese Girls" (1945).

 The film portrays the life of Franz Jauner (1832–1900), a leading musical figure in the city.

 It is both an operetta film and a Wiener Film.
</item 16>

<item 17>
The Inheritors (1998 film)
The Inheritors (original German title "Die Siebtelbauern" – "The Seventh-Part Farmers") is a 1998 Austrian-German film directed by Stefan Ruzowitzky.

 It stars Simon Schwarz and Sophie Rois and has won numerous awards.

 The film was selected as the Austrian entry for the Best Foreign Language Film at the 71st Academy Awards, but was not accepted as a nominee.
</item 17>

<item 18>
Flight and expulsion of Germans (1944–50)
During the later stages of World War II and the post-war period, German citizens and people of German ancestry were expelled from various Eastern European
countries and sent to the remaining territory of Germany and Austria.

 After 1950, some emigrated to the United States, Australia, and other countries from there.

 The areas affected included the former eastern territories of Germany, which were annexed by Poland and the Soviet Union after the war, as well as Germans who
were living within the prewar borders of Poland, Czechoslovakia, Hungary, Romania, Yugoslavia, and the Baltic States.

 The Nazis had made plans—only partially completed before the Nazi defeat—to remove many Slavic and Jewish people from Eastern Europe and settle the area with
Germans.

 The post war expulsion of the Germans formed a major part of the geopolitical and ethnic reconfiguration of Eastern Europe in the aftermath of World War II,
that attempted to create ethnically homogeneous nations within redefined borders.

 Between 1944 and 1948 about 31 million people, including ethnic Germans ('Volksdeutsche') as well as German citizens ('Reichsdeutsche'), were permanently or
temporarily moved from Central and Eastern Europe.
</item 18>

<item 19>
Hundsheimer Berg
Hundsheimer Berg is a hill located in the Hundsheimer Berge hill range in Lower Austria, Austria close to the border with Slovakia.

 Its peak is 481 m above sea level which makes it the highest hill in the Hundsheimer Berge.

 The north slopes of the Hundsheimer Berg are covered with forests while the southern slopes have a steppe vegetation.

 Since 1965, a nature reserve with the same name, "Hundsheimer Berg", is located on these southern slopes.
</item 19>

<item 20>
Karl Anselm, 4th Prince of Thurn and Taxis
Karl Anselm, 4th Prince of Thurn and Taxis, full German name: "Karl Anselm Fürst von Thurn und Taxis" (2 June 1733, Frankfurt am Main, Free Imperial City of
Frankfurt, Holy Roman Empire – 13 November 1805, Winzer bei Regensburg, Electorate of Bavaria, Holy Roman Empire) was the fourth Prince of Thurn and Taxis,
Postmaster General of the Imperial Reichspost, and Head of the Princely House of Thurn and Taxis from 17 March 1773 until his death on 13 November 1805.

 Karl Anselm served as "Prinzipalkommissar" at the Perpetual Imperial Diet in Regensburg for Joseph II, Holy Roman Emperor and Francis II, Holy Roman Emperor
from 1773 to 1797.
</item 20>
=== END ITEM id=32c68fbb062773e7 ===
