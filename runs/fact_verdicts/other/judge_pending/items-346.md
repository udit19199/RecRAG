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

=== ITEM id=0a70e18e54c0873f ===
Gold sentences and facts:
Sentence 0:  Related fields of study include Islamic philosophy and Sufism.
  Fact 0.0: Related fields of study include Islamic philosophy.
  Fact 0.1: Related fields of study include Sufism.
Sentence 1: Sufism or Taṣawwuf (Arabic: الْتَّصَوُّف [sect]; personal noun: صُوفِيّ - "ṣūfiyy"/ "ṣūfī", مُتَصَوّف - "mutaṣawwūf"), which is often defined as "Islamic mysticism", "the inward dimension of Islam", or "the phenomenon of mysticism within Islam", is a mystical trend in Islam "characterized ... [by particular] values, ritual practices, doctrines and institutions" which began very early on in Islamic history and which represents "the main manifestation and the most important and central crystallization of" mystical practice in Islam.
  Fact 1.0: Sufism is also called Taṣawwuf.
  Fact 1.1: The Arabic name for Sufism is الْتَّصَوُّف [sect].
  Fact 1.2: The personal noun for a Sufi is صُوفِيّ, transliterated as 'ṣūfiyy' or 'ṣūfī'.
  Fact 1.3: The personal noun mutaṣawwūf is مُتَصَوّف.
  Fact 1.4: Sufism is often defined as 'Islamic mysticism'.
  Fact 1.5: Sufism is often defined as 'the inward dimension of Islam'.
  Fact 1.6: Sufism is often defined as 'the phenomenon of mysticism within Islam'.
  Fact 1.7: Sufism is a mystical trend in Islam.
  Fact 1.8: Sufism is characterized by particular values, ritual practices, doctrines and institutions.
  Fact 1.9: Sufism began very early on in Islamic history.
  Fact 1.10: Sufism represents the main manifestation of mystical practice in Islam.
  Fact 1.11: Sufism represents the most important and central crystallization of mystical practice in Islam.

Retrieved items:
<item 1>
Transoxiana
Transoxiana (also spelled Transoxania), known in Arabic sources as Mā warāʼ al-Nahr (Arabic: ما وراء النهر‎ ‎ ] – 'what [is] beyond the [Oxus] river') and in
Persian as Farārūd (Persian: فرارود‎ ‎ , ] —'beyond the [Amudarya] river'), is the ancient name used for the portion of Central Asia corresponding approximately
with modern-day Uzbekistan, Tajikistan, southern Kyrgyzstan, and southwest Kazakhstan.

 Geographically, it is the region between the Amu Darya (Ancient Greek: Ώξος "Ốxos") and Syr Darya rivers.

 The area had been known to the Romans as Transoxania (Land beyond the Oxus), to the Arabs as Mawarannahr (Land Beyond the River), and to the Iranians as Turan,
a term used in the Persian national epic Shahnameh.
</item 1>

<item 2>
Omid Safi
Omid Safi is an American Professor of Asian and Middle Eastern Studies at Duke University, where he is the Director of Duke Islamic Studies Center, and a
columnist for On Being.

 Dr. Safi specializes in Islamic mysticism (Sufism), contemporary Islamic thought and medieval Islamic history.

 He has served on the board of the Pluralism project at Harvard University and is the co-chair of the steering committee for the Study of Islam and the Islamic
Mysticism Group at the American Academy of Religion.

 Before joining Duke University, Dr. Safi was a professor at the University of North Carolina Chapel Hill.
</item 2>

<item 3>
Umar Ibn Abi Rabi'ah
'Umar ibn Abi Rabi'ah al-Makhzumi (November 644, Mecca – 712/719, Mecca, full name: Abū ’l-Khattāb Omar Ibn Abd Allah Ibn Abi Rabia Ibn al-Moghaira Ibn Abd
Allah Ibn Omar Ibn Makhzūm Ibn Yakaza Ibn Murra al-Makhzūmi) was an Arabic poet.

 He was born into a wealthy family of the Quraish tribe of Mecca, his father being Abd Allah and his mother Asmā bint Mukharriba.

 He was characterised by the biographer Ibn Khallikan as 'the best poet ever produced by the tribe of Koraish'.
</item 3>

<item 4>
Lawrencepur, Punjab, Pakistan
Hazrat Baba Jee Sahib is Qutb, Qutb of this time, Sufi Mystic ( Islamic mysticism ), Wali of Allah , acknowledged by various Islamic Scholars, Sufi Masters ,
Sufi Saints from all over the world.
</item 4>

<item 5>
Moinuddin Chishti
1325) and Amir Khusrow (d. 1325).

 As such, Muʿīn al-Dīn Chishtī's legacy rests primarily on his having been "one of the most outstanding figures in the annals of Islamic mysticism."

 Additionally, Muʿīn al-Dīn Chishtī is also notable for having been one of the first major Islamic mystics to formally allow his followers to incorporate the
"use of music" in their devotions, liturgies, and hymns to God, which he did so in order to make the foreign Arab faith more relatable to the indigenous peoples
who had recently entered the religion or whom he sought to convert.
</item 5>

<item 6>
Shia Muslims in the Arab world
Smaller Shia groups are present in Egypt and Jordan.

 Despite the heavy presence of Shia Muslims in some Arab countries, particularly among the population of the Persian Gulf Arab countries, they have been treated
poorly throughout history.

 Additionally, in recent times, Shia Muslims along with Kurds have faced genocide by the pan-Arabist regime of Saddam Hussein.

 For both historical and political reasons, the Shia have fared rather poorly in much of the Arab world, and the topic of Shi‘ism and Shia groups is one of the
most sensitive issues for the Sunni elite.

 This article discusses both the history of Shī‘a Islam in the Arab world from the dawn of Islam and their current situation in the Arabic-speaking world.
</item 6>

<item 7>
A Hidden Treasure
Hidden Treasure (Arabic: کنزاً مخفیاً‎ ‎ ) is a Hadith Qudsi that has a very prominent role in Islamic mysticism and Islamic philosophy.
</item 7>

<item 8>
Reynold A. Nicholson
Reynold Alleyne Nicholson, or R. A. Nicholson (18 August 1868 – 27 August 1945), was an eminent English orientalist, scholar of both Islamic literature and
Islamic mysticism and widely regarded as one of the greatest Rumi (Mevlana or Mawlana) scholars and translators in the English language.
</item 8>

<item 9>
Madonna Studies
Madonna Studies is a term which has been used to refer to a development of a field in several studios since late 1980s.

 One writer described the "institutionalization of a major subdivision of American media studies into Madonna studies".

 The field related to the study of and interpretation of the work of American pop musician Madonna using an interdisciplinary approach incorporating cultural
studies and media studies.

 A notable compendium of essays titled "The Madonna Connection" was published in 1992.

 Controversy over this field of study stemmed from discussions over the intellectual worth of pursuing academic inquiry into a pop musician, with some arguing
the field was nothing more than pop cultural commentary.
</item 9>

<item 10>
Ovamir Anjum
Ovamir Anjum is the Imam Khattab Chair of Islamic Studies at the Department of Philosophy, University of Toledo.

 He studies the connections between theology, ethics, politics, and law in classical and medieval Islam, with a subfocus on its comparisons with western
thought.

 Related fields of study include Islamic philosophy and Sufism.
</item 10>

<item 11>
Shia Muslims in the Arab world
Islam is historically divided into two major sects, Sunni and Shia Islam, each with its own sub-sects.

 Large numbers of Shia Arab Muslims live in some Arab countries including Lebanon, Yemen, Iraq, Saudi Arabia, Kuwait, Oman, the UAE, and Qatar.

 Shia Muslims are a numerical majority in Iraq and Bahrain.

 Approximately half of the population in Yemen are Shia Muslims.

 Exactly half of Muslims in Lebanon are Shia Muslims.

 There is also a very large population of Shia Muslims living in the Arab Persian Gulf countries especially in Saudi Arabia.

 Approximately the whole population of East Saudi Arabia, the Eastern Province are Shia Muslims.

 Although government statistics claim that roughly only 20-40% of the Muslim population are Shia Muslims, there has been dispute to the authenticity of this
figure and recent reports and investigations indicate that there is in fact a much larger population of Shia Muslims present, with estimate figures over 45% or
even making the majority of Muslim population.

 Saudi Arabia follows a strict recently established sect of Islam, Wahhabism, there is little freedom of religion between the different sects even whilst all of
the population are Muslims.
</item 11>

<item 12>
Irfan
In Islam, ‘Irfaan (Arabic/Persian/Urdu: عرفان ; Turkish: "İrfan" ), also spelt "Irfaan" and "Erfan", literally ‘knowledge, awareness, wisdom’, is gnosis.

 Islamic mysticism can be considered as a vast range that engulfs theoretical and practical and conventional mysticism and has been intertwined with sufism and
in some cases they are assumed identical.

 however Islamic mysticism is assumed as one of the Islamic sciences alongside theology and philosophy.

 Islamic’s mysticism is cognition and knowledge that love has been intertwined through it with structure of revelation in Islam.
</item 12>

<item 13>
Moinuddin Chishti
Chishtī Muʿīn al-Dīn Ḥasan Sijzī (1142–1236 CE), known more commonly as Muʿīn al-Dīn Chishtī or Moinuddin Chishti, or reverently as a Shaykh Muʿīn al-Dīn or
Hazrat Muʿīn al-Dīn or Khwājā Muʿīn al-Dīn by South Asian Muslims, was a Persian Muslim preacher, ascetic, religious scholar, philosopher, and mystic from
Sistan, who eventually ended up settling in the Indian subcontinent in the early 13th-century, where he promulgated the famous Chishtiyya order of Sunni
mysticism.

 This particular "tariqa" (order) became the dominant Muslim spiritual group in medieval India and many of the most beloved and venerated Indian Sunni saints
were Chishti in their affiliation, including Nizamuddin Awliya (d. 1325) and Amir Khusrow (d. 1325).
</item 13>

<item 14>
Animality studies
Animality studies is an emerging interdisciplinary academic field focused on the cultural study of animals and animality.

 It can be distinguished from animal studies and critical animal studies by its resistance to animal rights or animal welfare as an explicit justification for
work in this field.

 According to Michael Lundblad, "If animal studies can be seen as work that explores representations of animality and related discourses with an emphasis on
advocacy for nonhuman animals, animality studies becomes work that emphasizes the history of animality in relation to human cultural studies, without an
explicit call for nonhuman advocacy."
</item 14>

<item 15>
Inderpal Grewal
Inderpal Grewal is a professor of Women's, Gender and Sexuality Studies at Yale University, and a key figure in the academic discipline of women's studies.

 She is an influential feminist scholar whose research interests include transnational and postcolonial feminist theory; feminism and human rights;
nongovernmental organizations and theories of civil society and citizenship; law and subjectivity; travel and mobility and South Asian cultural studies.

 Together with Caren Kaplan, Grewal is best known for her work as a founder of the field of transnational feminist cultural studies or transnational feminism.

 She has served on the Editorial and Advisory Boards of core journals in the field of feminist cultural studies, Women's Studies Quarterly; Jouvert: Journal of
Postcolonial Studies and Meridians: feminisms, race, transnationalism.

 She is also one of three series editors for the "New Wave in Women's Studies" book series published by Duke University Press.

, and blogs about gender issues for the Huffington Post.
</item 15>

<item 16>
Gorgias Press
Gorgias Press is an academic publisher of books and journals covering a range of religious and language studies that include Syriac language, Eastern
Christianity, Ancient Near East, Arabic and Islam, Early Christianity, Judaism, and more.

 Gorgias Press was founded in 2001 by George Kiraz, and is based in Piscataway, New Jersey.

 Authors include Sebastian Brock, Clinton Bennett, David C. Parker, Andrei Orlov, Iain Torrance, Philip Khuri Hitti, George Percy Badger, Ignatius Zakka I Iwas,
Ignatius Afram I Barsoum, Ignatius Elias III, Carl Brockelmann, Aziz Suryal Atiya, and William Hatch.
</item 16>

<item 17>
Abdal
Abdāl ("lit": substitutes, but which can also mean "generous" ["karīm"] and "noble" ["sharīf"]) is a term used in Islamic metaphysics and Islamic mysticism,
both Sunni and Shiite, to refer to a particularly important group of God's saints.

 In the tradition of Sunni Islam in particular, the concept attained an especially important position in the writings of the Sunni mystics and theologians,
whence it appears in the works of Sunni authorities as diverse as Abu Talib al-Makki (d. 956), Ali Hujwiri (d. 1072), Ibn Asakir (d. 1076), Khwaja Abdullah
Ansari (d. 1088), and Ibn Khaldun (d. 1406).
</item 17>

<item 18>
Dawud Tai
Abu Solaiman Dawud ibn Nosair al-Ta’i, usually referred to as Dawud Tai, (died between 777 and 782) was a Islamic scholar and Sufi mystic.

 His disciples included many influential personalities of Islamic mysticism, e.g., Maruf Karkhi and Ahmad al-Buni.
</item 18>

<item 19>
Sufism
Sufism or Taṣawwuf (Arabic: الْتَّصَوُّف [sect]; personal noun: صُوفِيّ - "ṣūfiyy"/ "ṣūfī", مُتَصَوّف - "mutaṣawwūf"), which is often defined as "Islamic
mysticism", "the inward dimension of Islam", or "the phenomenon of mysticism within Islam", is a mystical trend in Islam "characterized ... [by particular]
values, ritual practices, doctrines and institutions" which began very early on in Islamic history and which represents "the main manifestation and the most
important and central crystallization of" mystical practice in Islam.

 Although the overwhelming majority of Sufis, both pre-modern and modern, have been adherents of Sunni Islam, there nevertheless also developed certain strands
of Sufi practice within the ambit of Shia Islam during the late medieval period.
</item 19>

<item 20>
Ethnic religion
In religious studies, ethnic religion (or indigenous religion) is the expression of religion associated with a particular ethnic group.

 Ethnic religions are often distinguished from religions which claim to not be limited in ethnic or national scope, such as Christianity or Islam.

 Ethnic religions do not have to be excluded to independent religions.

 Some localized denominations of global religions are practiced solely by certain ethnic groups, with ethnic groups like the Assyrians following a unique
denominational structure of Christianity known as the Assyrian Church of the East.
</item 20>
=== END ITEM id=0a70e18e54c0873f ===

=== ITEM id=431ebec9de26d149 ===
Gold sentences and facts:
Sentence 0: While studying at the University of Michigan, he played with visiting musicians such as Dizzy Gillespie, Miles Davis, Thad Jones and Billy Mitchell, before going on to play with Sonny Stitt, Count Basie and Al McKibbon, Cannonball Adderley, Percy Heath, Philly Joe Jones, Lou Donaldson, Donald Byrd, Kenny Dorham and Zoot Sims.
  Fact 0.0: The musician studied at the University of Michigan.
  Fact 0.1: While studying at the University of Michigan, the musician played with visiting musician Dizzy Gillespie.
  Fact 0.2: While studying at the University of Michigan, the musician played with visiting musician Miles Davis.
  Fact 0.3: While studying at the University of Michigan, the musician played with visiting musician Thad Jones.
  Fact 0.4: While studying at the University of Michigan, the musician played with visiting musician Billy Mitchell.
  Fact 0.5: After that, the musician played with Sonny Stitt, Count Basie and Al McKibbon.
  Fact 0.6: After that, the musician played with Cannonball Adderley, Percy Heath, Philly Joe Jones and Lou Donaldson.
  Fact 0.7: After that, the musician played with Donald Byrd, Kenny Dorham and Zoot Sims.
Sentence 1: Miles Dewey Davis III (May 26, 1926September 28, 1991) was an American jazz trumpeter, bandleader, and composer.
  Fact 1.0: Miles Dewey Davis III was born on May 26, 1926.
  Fact 1.1: Miles Dewey Davis III died on September 28, 1991.
  Fact 1.2: Miles Dewey Davis III was an American jazz trumpeter.
  Fact 1.3: Miles Dewey Davis III was an American jazz bandleader.
  Fact 1.4: Miles Dewey Davis III was an American jazz composer.

Retrieved items:
<item 1>
Don Ellis
Donald Johnson Ellis (July 25, 1934 – December 17, 1978) was an American jazz trumpeter, drummer, composer, and bandleader.

 He is best known for his extensive musical experimentation, particularly in the area of time signatures. Later in his life he worked as a film composer,
contributing a score to 1971's "The French Connection" and 1973's "The Seven-Ups".
</item 1>

<item 2>
Miles Davis
Miles Dewey Davis III (May 26, 1926September 28, 1991) was an American jazz trumpeter, bandleader, and composer.

 He is among the most influential and acclaimed figures in the history of jazz and 20th century music.

 Davis adopted a variety of musical directions in his five-decade career which kept him at the forefront of a number of major stylistic developments in jazz.
</item 2>

<item 3>
Thad Jones
Thaddeus Joseph Jones (March 28, 1923 – August 20, 1986) was an American jazz trumpeter, composer, and bandleader who has been called "one of the all-time
greatest jazz trumpet soloists."
</item 3>

<item 4>
East Pole–West Pole divide
The East Pole–West Pole divide in the fields of cognitive psychology and cognitive neuroscience is an intellectual schism between researchers subscribing to the
nativist and empiricist schools of thought.

 The term arose from the fact that much of the theory and research supporting nativism, modularity of mind, and computational theory of mind originated at
several universities located on the East Coast, including Harvard University, the University of Michigan, Massachusetts Institute of Technology, and Tufts
University.

 Conversely, much of the research and theory supporting empiricism, emergentism, and embodied cognition originated at several universities located on the West
Coast, including the University of California, Berkeley, the Salk Institute, and, most notably, the University of California, San Diego.

 In reality, the divide is not so clear, with many universities and scholars on both coasts (as well as the Midwest and around the world) supporting each
position, as well as more moderate positions in between the two extremes.

 The phrase was coined by Jerry Fodor at an MIT conference on cognition, at which he referred to another researcher as a "West Coast theorist," apparently
unaware that the researcher worked at Yale University.
</item 4>

<item 5>
Fred Hersch
Fred Hersch (born October 21, 1955) is an American jazz pianist and educator.

 He has performed solo and led his own groups, including the Pocket Orchestra consisting of piano, trumpet, voice, and percussion.

 He was the first person to play weeklong engagements as a solo pianist at the Village Vanguard in New York City.

 He has recorded more than 70 of his jazz compositions.

 Hersch has been nominated for several Grammy Awards, and, as of December 2014, had been on the Jazz Studies faculty of the New England Conservatory since 1980
(with breaks).
</item 5>

<item 6>
George Albert Smith
George Albert Smith Sr. (April 4, 1870 – April 4, 1951) was an American religious leader who served as the eighth president of The Church of Jesus Christ of
Latter-day Saints (LDS Church).
</item 6>

<item 7>
Black Beauty: Miles Davis at Fillmore West
Black Beauty: Miles Davis at Fillmore West is a live double album by American jazz trumpeter, composer, and bandleader Miles Davis.

 It was recorded on April 10, 1970, at the Fillmore West in San Francisco, shortly after the release of the trumpeter's "Bitches Brew" album and the recording
of "Jack Johnson" (1971).

 "Black Beauty" was produced by Teo Macero, Davis' longtime record producer.
</item 7>

<item 8>
Jack Johnson (album)
Jack Johnson, later reissued as A Tribute to Jack Johnson, is a 1971 studio album and soundtrack by American jazz trumpeter, composer, and bandleader Miles
Davis.

 In 1970, Davis was asked by Bill Cayton to record music for his documentary of the same name on the life of boxer Jack Johnson.

 Johnson's saga resonated personally with Davis, who wrote in the album's liner notes of Johnson's mastery as a boxer, his affinity for fast cars, jazz,
clothes, and beautiful women, his unreconstructed blackness, and his threatening image to white men.

 This was the second film score he had composed, after "Ascenseur pour l'échafaud" in 1957.
</item 8>

<item 9>
Charles Brown (musician)
Tony Russell "Charles" Brown (September 13, 1922 – January 21, 1999) was an American blues singer and pianist whose soft-toned, slow-paced blues-club style
influenced blues performance in the 1940s and 1950s.

 He had several hit recordings, including "Driftin' Blues" and "Merry Christmas Baby".
</item 9>

<item 10>
Things Ain't What They Used to Be
In 1941 there was a strike against the American Society of Composers, Authors and Publishers, of which Duke Ellington was a member.

 Because of the strike he could not air his songs on the radio.

 Instead, he used songs written by his son Mercer and pianist Billy Strayhorn.

 Strayhorn's compositions of this time include "Take the 'A' Train", "Chelsea Bridge" and "Day Dream", and Mercer wrote "Things Ain't What They Used to Be",
"Blue Serge" and "Moon Mist".
</item 10>

<item 11>
Count Basie at Newport
Count Basie at Newport is a live album by jazz musician Count Basie and his orchestra.

 It was originally issued as Verve MGV 8243 and included only the tracks 1-8 and 13.

 Tracks 9-12 originally included in "Count Basie & Joe Williams/Dizzy Gillespie & Mary Lou Williams at Newport" (Verve MGV 8244).
</item 11>

<item 12>
Louis Smith (musician)
While studying at the University of Michigan, he played with visiting musicians such as Dizzy Gillespie, Miles Davis, Thad Jones and Billy Mitchell, before
going on to play with Sonny Stitt, Count Basie and Al McKibbon, Cannonball Adderley, Percy Heath, Philly Joe Jones, Lou Donaldson, Donald Byrd, Kenny Dorham and
Zoot Sims.
</item 12>

<item 13>
Count Basie
William James "Count" Basie (August 21, 1904 – April 26, 1984) was an American jazz pianist, organist, bandleader, and composer.

 His mother taught him to play the piano and he started performing in his teens.

 Dropping out of school, he learned to operate lights for vaudeville and to improvise accompaniment for silent films at a local movie theater in his home town
of Red Bank, New Jersey.

 By age 16, he increasingly played jazz piano at parties, resorts and other venues.

 In 1924, he went to Harlem, where his performing career expanded; he toured with groups to the major jazz cities of Chicago, St. Louis and Kansas City.

 In 1929 he joined Bennie Moten's band in Kansas City, and played with them until Moten's death in 1935.
</item 13>

<item 14>
Richard F. Wilson
Richard F. Wilson was selected to be Illinois Wesleyan University's 18th President on April 6, 2004 and took office on July 1, 2004.

 He was inaugurated on April 9, 2005.

 He had spent the previous 26 years at the University of Illinois at Urbana-Champaign, leaving as associate chancellor for development and vice president of the
University of Illinois Foundation.

 Mr. Wilson is a Ph.D. graduate of the University of Michigan.

 Wilson announced his intended retirement from Illinois Wesleyan, to take place around June 2015 or whenever a successor is named and transitioned.
</item 14>

<item 15>
George A. Smith
George Albert Smith (June 26, 1817 – September 1, 1875) (known throughout his life as George A. Smith) was an early leader in the Latter-day Saint movement.

 He served in the Quorum of the Twelve Apostles and as a member of the First Presidency of The Church of Jesus Christ of Latter-day Saints (LDS Church).
</item 15>

<item 16>
Louis Smith (gymnast)
Louis Antoine Smith, MBE (born 22 April 1989) is a British artistic gymnast.

 He received a bronze medal and a silver medal on the pommel horse at the 2008 Beijing Olympics and the 2012 London Olympics respectively, with the former
marking the first time a British gymnast had placed in an Olympic event since 1928.

 He followed this up with a second consecutive silver medal on the pommel horse at the 2016 Rio Olympics, finishing behind teammate Max Whitlock.

 Smith was part of the Great Britain team that took the bronze in the men's artistic team all-around at the 2012 London Olympics.

 He is the only British gymnast to win Olympic medals in three separate Games.

 In 2015 he became the European champion on Pommel Horse.
</item 16>

<item 17>
Paul Smith (defensive end)
Paul Edward Smith (August 13, 1945 – March 14, 2000) was a collegiate and professional American football defensive end.

 Smith was selected in the 1968 Common Draft by the American Football League's Denver Broncos and played in the National Football League for the Broncos and
Washington Redskins.
</item 17>

<item 18>
Marty Marsala
Marty Marsala (2 April 1909 – 27 April 1975) was an American jazz trumpeter born in Chicago, perhaps best known for working from 1926-1946 with his brother Joe
Marsala in a big band in New York City and Chicago.

 He had also toured with various artists, such as Chico Marx and Miff Mole, to name a few.

 During the 1940s Marsala was a celebrated West Coast jazz trumpeter, commuting back and forth from Chicago to San Francisco frequently.

 In various club settings Marsala shared stages with Earl Hines and Sidney Bechet.
</item 18>

<item 19>
Agharta (album)
Agharta is a 1975 live double album by American jazz trumpeter, composer, and bandleader Miles Davis.

 By the time he recorded the album, Davis was 48 years old and had alienated many in the jazz community while attracting younger rock audiences with his radical
electric fusion music.

 After experimenting with different line-ups, he established a stable live band in 1973 and toured constantly for the next two years, despite physical pain from
worsening health and emotional instability brought on by substance abuse.

 During a three-week tour of Japan in 1975, the trumpeter performed two concerts at the Festival Hall in Osaka on February 1; the afternoon show produced
"Agharta" and the evening show was released as "Pangaea" the following year.
</item 19>

<item 20>
Here Comes Louis Smith
Here Comes Louis Smith is the debut album by American trumpeter Louis Smith recorded in 1958 and released on the Blue Note label.

 Originally recorded for the Transition label, the company went out of business shortly afterwards and before the recording could be released.

 The album masters were acquired by Blue Note's Alfred Lion.
</item 20>
=== END ITEM id=431ebec9de26d149 ===

=== ITEM id=603aaa01045a48e9 ===
Gold sentences and facts:
Sentence 0: A main vertical stroke is called a stem . The letter m has three , the left , middle , and right stems . The central stroke of an s is called the spine . When the stroke is part of a lowercase and rises above the height of an x ( called the x height ) , it is called an ascender . Letters with ascenders are bdfhkl . A stroke which drops below the baseline is a descender . Letters with descenders are gjpqy . An arching stroke is called a shoulder as in the top of an R or sometimes just an arch , as in hnm . A closed curved stroke is called a bowl in bdopq DOPQ ; B has two bowls . A trailing outstroke , as in jy JQR is called a tail . The inferior diagonal stroke in K is called leg . A short horizontal stroke , as in the center of ef and the middle stroke of EF , is called a bar . When the strokes connect as in A and H or cross strokes as in t is also known as crossbar . A longer horizontal stroke at the top or bottom , as in ET , is called an arm . The bottom of the two - story g is called a loop ; the very short stroke at the top is called the ear . ij each have a dot , jot , or tittle . Angles of strokes are called apices if at the top and vertices if at the bottom . w has one apex and two vertices ; v has one vertex .
  Fact 0.0: A main vertical stroke is called a stem.
  Fact 0.1: The letter m has three stems: the left stem, the middle stem, and the right stem.
  Fact 0.2: The central stroke of an s is called the spine.
  Fact 0.3: When a stroke is part of a lowercase letter and rises above the height of an x (called the x height), it is called an ascender.
  Fact 0.4: The letters with ascenders are b, d, f, h, k, and l.
  Fact 0.5: A stroke which drops below the baseline is called a descender.
  Fact 0.6: The letters with descenders are g, j, p, q, and y.
  Fact 0.7: An arching stroke is called a shoulder, as in the top of an R.
  Fact 0.8: An arching stroke is sometimes just called an arch, as in h, n, and m.
  Fact 0.9: A closed curved stroke is called a bowl, as in b, d, o, p, q, D, O, P, and Q.
  Fact 0.10: The letter B has two bowls.
  Fact 0.11: A trailing outstroke, as in j, y, J, Q, and R, is called a tail.
  Fact 0.12: The inferior diagonal stroke in K is called a leg.
  Fact 0.13: A short horizontal stroke, as in the center of e and f and the middle stroke of E and F, is called a bar.
  Fact 0.14: When strokes connect, as in A and H, or cross, as in t, the stroke is also known as a crossbar.
  Fact 0.15: A longer horizontal stroke at the top or bottom, as in E and T, is called an arm.
  Fact 0.16: The bottom of the two-story g is called a loop.
  Fact 0.17: The very short stroke at the top of the two-story g is called the ear.
  Fact 0.18: The letters i and j each have a dot, jot, or tittle.
  Fact 0.19: Angles of strokes are called apices if at the top.
  Fact 0.20: Angles of strokes are called vertices if at the bottom.
  Fact 0.21: The letter w has one apex and two vertices.
  Fact 0.22: The letter v has one vertex.

Retrieved items:
<item 1>
Typeface anatomy
`` Typeface Mechanics : 001 '' . Frere - Jones Type . Retrieved 17 April 2016 . Frere - Jones , Tobias . `` Typeface Mechanics : 002 '' . Frere - Jones Type .
Retrieved 17 April 2016 . Coles , Stephen . `` The Anatomy of Type '' . Blog for Coles ' 2012 book The Anatomy of Type : A Graphic Guide to 100 Typefaces . ``
Glossary '' . FontShop . Monotype . ( hide ) Typography terminology Page Canons of page construction Column Even working Margin Page numbering Pagination Pull
quote Recto and verso Paragraph Alignment Justification Leading River Sentence spacing Widows and orphans Character Typeface anatomy Counter Diacritics Dingbat
Glyph Initial Kerning Letter - spacing Ligature Subscript and superscript Swash Text figures Tittle Capitalization ALL CAPS Camel Case Letter case Petite caps
Small caps Visual distinction Italics Oblique Bold Color Underline Blackboard bold Blackletter Infɑnt Vertical aspects Ascender Baseline Cap height Descender
Median Overshoot x-height Classifications Roman type Antiqua ( old style ) Didone ( modern ) Sans - serif Script Serif Slab serif Transitional Reverse
</item 1>

<item 2>
Church Fathers
He was evidently a lawyer in Rome . He is said to have introduced the Latin term trinitas with regard to the Divine ( Trinity ) to the Christian vocabulary (
but Theophilus of Antioch already wrote of `` the Trinity , of God , and His Word , and His wisdom '' , which is similar but not identical to the Trinitarian
wording ) , and also probably the formula `` three Persons , one Substance '' as the Latin `` tres Personae , una Substantia '' ( itself from the Koine Greek ``
τρεῖς ὑποστάσεις , ὁμοούσιος ; treis Hypostases , Homoousios '' ) , and also the terms vetus testamentum ( Old Testament ) and novum testamentum ( New Testament
) . In his Apologeticus , he was the first Latin author who qualified Christianity as the vera religio , and systematically relegated the classical Roman Empire
religion and other accepted cults to the position of mere `` superstitions '' . Later in life , Tertullian joined the Montanists , a heretical sect that
appealed to his rigorism .
</item 2>

<item 3>
Typeface anatomy
Harper Design , 2013 . ^ Jump up to : Dean , Paul ( 27 March 2008 ) . `` eXtreme Type Terminology . Part 2 : Anatomy of a Letterform '' . I Love Typography .
Further reading ( edit ) Gaskell , Philip ( January 1976 ) . `` A nomenclature for the letterforms of roman type '' . Visible Language . 10 ( 1 ) : 41 -- 51 .
External links ( edit ) Wikimedia Commons has media related to Examples of typography terms . Armannsson , Sigurdur ( 6 July 2009 ) . `` Wallpaper : Font
Anatomy '' . Font.is . Full - size image ( 1920 × 1200 ) Dean , Paul ( 2008 ) . eXtreme Type Terminology -- Part 1 , Part 2 , Part 3 , Part 4 and Part 5 Devroye
, Luc . `` Hoefler & Frere - Jones '' . Retrieved 21 January 2015 . Frere - Jones , Tobias . `` Typeface Mechanics : 001 '' . Frere - Jones Type .
</item 3>

<item 4>
In October 1989, marking its 50th anniversary and distinguishing Toyota from the newly launched Lexus brand, Toyota introduced a worldwide logo first seen on
the Celsior. Its three ovals form a “T”: the overlapping inner ovals symbolize customer-company trust and mutual benefit, while the outer oval represents global
technological expansion and future potential. The logo appeared widely on Toyota vehicles and materials from 1990. In traditional-Chinese-speaking regions such
as Hong Kong and Taiwan, Toyota is called
</item 4>

<item 5>
The Curse of Oak Island
They find a carving of a multi-armed cross and offer an unsupported theory that it is a representation of the `` Tree of Life '' and that it is the same as
Nolan 's Cross on the island . A theory is presented that the cave carving may represent an `` earlier version '' of the `` Tree of Life '' . Based on the
information discovered in France , the team concludes that the Oak Island swamp should be excavated again . 54 10 `` The Signs Of A Cross '' January 16 , 2018 (
2018 - 01 - 16 ) 3.34 Eight pages of what is alleged to be a transcript of an incomplete log of an unnamed ship are presented . It is claimed , without any
evidence , that the log is from a French ship which participated in the Duc d'Anville Nova Scotia expedition of 1746 . More wood , a bone and a metal spike are
brought up from a borehole in the money pit area . The shaft excavation reaches an obstruction at 170 feet . A small lead cross is found at Smith 's Cove .
</item 5>

<item 6>
Typeface anatomy
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 6>

<item 7>
Typeface anatomy
The central stroke of an s is called the spine . When the stroke is part of a lowercase and rises above the height of an x ( called the x height ) , it is
called an ascender . Letters with ascenders are bdfhkl . A stroke which drops below the baseline is a descender . Letters with descenders are gjpqy . An arching
stroke is called a shoulder as in the top of an R or sometimes just an arch , as in hnm . A closed curved stroke is called a bowl in bdopq DOPQ ; B has two
bowls . A trailing outstroke , as in jy JQR is called a tail . The inferior diagonal stroke in K is called leg . A short horizontal stroke , as in the center of
ef and the middle stroke of EF , is called a bar . When the strokes connect as in A and H or cross strokes as in t is also known as crossbar . A longer
horizontal stroke at the top or bottom , as in ET , is called an arm . The bottom of the two - story g is called a loop ; the very short stroke at the top is
called the ear .
</item 7>

<item 8>
Toyota
To remedy this , Toyota introduced a new worldwide logo in October 1989 to commemorate the 50th year of the company , and to differentiate it from the newly
released luxury Lexus brand . The logo made its debut on the 1989 Toyota Celsior and quickly gained worldwide recognition . The three ovals in the new logo
combine to form the letter `` T '' , which stands for Toyota . The overlapping of the two perpendicular ovals inside the larger oval represents the mutually
beneficial relationship and trust between the customer and the company while the larger oval surrounding both of these inner ovals represents the `` global
expansion of Toyota 's technology and unlimited potential for the future '' . Hubcap of 1936 Toyota AA , with the old `` Toyoda '' name The new logo started
appearing on all printed material , advertisements , dealer signage , and the vehicles themselves in 1990 . In predominantly Chinese - speaking countries or
regions using traditional Chinese characters , e.g. Hong Kong and Taiwan , Toyota is known as `` 豐田 '' . In Chinese - speaking countries using simplified
Chinese characters ( e.g.
</item 8>

<item 9>
Typeface anatomy
This made it possible to mix typefaces from completely different genres such as sans - serifs and serifs and have the cap height , baseline and linespacing
match perfectly , something not possible with most digital fonts . It even allowed mixing of different sizes of type with a consistent baseline . It however had
the disadvantage of often forcing typefaces to be issued with cropped descenders compared to historical typefaces , to allow tight linespacing . A `` script
line '' or `` art line '' was used for more delicate fonts with long descenders . Titling capitals , meanwhile , were issued taking up the whole space of the
metal type area , with no room for descenders . See also ( edit ) Type design Type foundry Typography Typesetting References ( edit ) Jump up ^ Studer , Anton (
29 February 2016 ) . `` Is What I See What I Get ? -- Math & Optics in Type Design '' . Typographica . Retrieved 17 April 2016 . ^ Jump up to : Carter , Bob ;
Day , Ben ; Meggs , Philip ( 2007 ) . Typographic Design : Form and Communication .
</item 9>

<item 10>
Typeface anatomy
Typographers also speak of an instroke , where one starts writing the letter , as at the top of acf , and an outstroke , where the pen leaves off , as at the
bottom of cejkty . Typefaces are born from the struggle between rules and results . Squeezing a square about 1 % helps it look more like a square ; to appear
the same height as a square , a circle must be measurably taller . The two strokes in an X are n't the same thickness , nor are their parallel edges actually
parallel ; the vertical stems of a lowercase alphabet are thinner than those of its capitals ; the ascender on ad is n't the same length as the descender on ap
, and so on . For the rational mind , type design can be a maddening game of drawing things differently in order to make them appear the same . Hoefler & Frere
- Jones A main vertical stroke is called a stem . The letter m has three , the left , middle , and right stems . The central stroke of an s is called the spine
.
</item 10>

<item 11>
Typeface anatomy
Typeface Anatomy - wikipedia Typeface Anatomy Jump to : navigation , search Typographic parts of a glyph : 1 ) x-height ; 2 ) ascender line ; 3 ) apex ; 4 )
baseline ; 5 ) ascender ; 6 ) crossbar ; 7 ) stem ; 8 ) serif ; 9 ) leg ; 10 ) bowl ; 11 ) counter ; 12 ) collar / link / neck ; 13 ) loop ; 14 ) ear ; 15 ) tie
; 16 ) horizontal bar ; 17 ) arm ; 18 ) vertical bar ; 19 ) cap height ; 20 ) descender line . Typeface anatomy describes the graphic elements that make up
printed letters in a typeface . Contents ( hide ) 1 Strokes 2 Terminals 3 Space 4 Proportions 5 Metal type era 6 See also 7 References 8 Further reading 9
External links Strokes ( edit ) The strokes are the components of a letterform . Strokes may be straight , as in klvwxz , or curved , as in cos . If straight ,
they may be horizontal , vertical , or diagonal ; if curved , open or closed .
</item 11>

<item 12>
Church Fathers
( 1913 ) . `` St. John Chrysostom '' . Catholic Encyclopedia . New York : Robert Appleton Company . Jump up ^ Walter Laqueur , The Changing Face of Antisemitism
: From Ancient Times To The Present Day , ( Oxford University Press : 2006 ) , p. 48 . ISBN 0 - 19 - 530429 - 2 . 48 Jump up ^ Yohanan ( Hans ) Lewy , `` John
Chrysostom '' in Encyclopaedia Judaica ( CD - ROM Edition Version 1.0 ) , Ed . Cecil Roth ( Keter Publishing House : 1997 ) . ISBN 965 - 07 - 0665 - 8 . ^ Jump
up to : Cross , F.L. , ed . The Oxford Dictionary of the Christian Church . New York : Oxford University Press . 2005 , article Tertullian Jump up ^ Vincent of
Lerins in 434 AD , Commonitorium , 17 , describes Tertullian as ' first of us among the Latins ' ( Quasten IV , p.
</item 12>

<item 13>
Typeface anatomy names the parts of letterforms: stems, spines, bowls, shoulders, bars, arms, legs, tails, loops, ears, ascenders, descenders, serifs, and
terminals. White spaces inside or between strokes are counters; angles are apices or vertices. Proportions, stroke contrast (stress), x-height, cap height, and
spacing affect weight, appearance, and legibility. Type design uses optical adjustments because mathematically equal shapes may not look equal
</item 13>

<item 14>
Typeface anatomy
ij each have a dot , jot , or tittle . Angles of strokes are called apices if at the top and vertices if at the bottom . w has one apex and two vertices ; v has
one vertex . The font shown in the example is stressed : strokes have varying widths . In this example , the stroke at the top of the g is thinner at the top
and bottom than on the sides -- a vertical stress . Terminals ( edit ) The terminals ( ends ) of instrokes and outstrokes often end in serif or sans - serif . A
seriffed terminal may be described as a wedge , bulbous , teardrop , slab , etc. , depending on the design of the type . Sorting typefaces can be practical
based on its look . A clue feature is to define the serif style . Some designs also have spurs , which are smaller than serifs and appear on angles rather than
at a terminal , as on e or G . Space ( edit ) Areas of negative space ( white space ) formed by straight or curved strokes are called counters . Closed counters
are found in abdegopq ABDOPQR , and open counters in acefhmnrstu .
</item 14>

<item 15>
Post and lintel
As with the Roman temple portico front and its descendents in later classical architecture , trabeated features were often retained in parts of buildings as an
aesthetic choice . The classical orders of Greek origin were in particular retained in buildings designed to impress , even though they usually had little or no
structural role . Contents ( hide ) 1 Lintel beams 2 Engineering 3 See also 4 Notes 5 References Lintel beams ( edit ) Further information : Beam ( structure )
In architecture , a post-and - lintel or trabeated system refers to the use of horizontal beams or lintels which are borne up by columns or posts . The name is
from the Latin trabs , beam ; influenced by trabeatus , clothed in the trabea , a ritual garment . A noteworthy example of a trabeated system is in Volubilis ,
from the Roman era , where one side of the Decumanus Maximus is lined with trabeated elements , while the opposite side of the roadway is designed in arched
style . In India the style was used originally for wooden construction , but later the technique was adopted for stone structures for decorated load - bearing
and purely ornamented non-structural purposes .
</item 15>

<item 16>
Church Fathers
549 ) Jump up ^ Herbermann , Charles , ed. ( 1913 ) . `` Tertullian '' . Catholic Encyclopedia . New York : Robert Appleton Company . Jump up ^ A History of
Christian Thought , Paul Tillich , Touchstone Books , 1972 . ISBN 0 - 671 - 21426 - 8 ( p. 43 ) Jump up ^ To Autolycus , Book 2 , chapter XV Jump up ^ Known in
Latin and Low Franconian as Ambrosius , in Italian as Ambrogio and in Lombard as Ambroeus . Jump up ^ Cross , F.L. , ed . The Oxford Dictionary of the Christian
Church . New York : Oxford University Press . 2005 , article Platonism Jump up ^ Pope St. Gregory I at about.com Jump up ^ Karim , Cyril Aphrem ( December 2004
) . Symbols of the cross in the writings of the early Syriac Fathers . Gorgias Press LLC . p. 3 . ISBN 978 - 1 - 59333 - 230 - 3 .
</item 16>

<item 17>
The team interprets a cave’s multi-armed cross as a possible early “Tree of Life,” likening it to Nolan’s Cross, and recommends re-excavating the swamp. An
alleged French ship log, wood, bone, and a spike are found or presented; shaft excavation hits an obstruction at 170 feet. A small lead cross at Smith’s Cove
prompts unsupported Templar and dating theories. Later finds include a spoon handle, brass, pottery, bone, and leather. The team reviews
</item 17>

<item 18>
Typeface anatomy
( old style ) Didone ( modern ) Sans - serif Script Serif Slab serif Transitional Reverse - contrast Blackletter type Fraktur Rotunda Schwabacher Textualis
Gaelic type Insular Uncial Specialist Record type Punctuation Dashes Hanging punctuation Hyphen - minus Hyphenation Prime mark Quotation mark Typesetting
Calligraphy etaoin shrdlu Font computer monospaced Font catalog Letterpress Lorem ipsum Microtypography Movable type Pangram Phototypesetting Punchcutting Type
color Type design Typeface Microprint list Typographic units Agate Cicero Em En Figure space Measure Paren space Pica Point traditional point - size names Thin
space Digital typography Character encoding Font formats Hinting Rasterization Typesetting software Typographic features Web typography Related Intentionally
blank page Style guide Type foundry Commons Portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Typeface_anatomy&oldid=835865029 '' Categories :
Typography Talk Contents About Wikipedia Polski Русский Edit links This page was last edited on 11 April 2018 , at 07 : 14 . Text is available under the
Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 18>

<item 19>
Typeface anatomy
The close counter in e is also named eye . Angles of white space , as in w , are corners ( w has three corners ) ; the term is not used for angles of strokes .
The small corner formed by a serif , whether curved or angular , is called the serif bracket . Proportions ( edit ) A subtle change in proportion impacts weight
, perception , measure , and legibility . The letterform height compared to its stroke width modifies the aspect ; this slight change in weight sometimes helps
to create emphasis . The disparity between thick and thin strokes , known as stress , alters optical perception . As an example , the initial san serif
typefaces used a constantly thin stroke . The technological advances allow drawing thinner strokes . Condense type occupies less space than expanded type , then
the text written on a page can be reduced to half a page. The capline and x-height ratio improve or decrease word legibility . Metal type era ( edit ) During
the late metal type period , many fonts ( particularly in American typefounding ) were issued to `` common line '' . This meant that they were made to
standardised proportions , so that fonts of different typefaces could be mixed with no difficulty .
</item 19>

<item 20>
macOS
The letter `` X '' in Mac OS X 's name refers to the number 10 , a Roman numeral . It is therefore correctly pronounced `` ten '' / tɛn / in this context .
However , it is also commonly pronounced like the letter `` X '' / ɛks / . The first version of Mac OS X , Mac OS X Server 1.0 , was a transitional product ,
featuring an interface resembling the classic Mac OS , though it was not compatible with software designed for the older system . Consumer releases of Mac OS X
included more backward compatibility . Mac OS applications could be rewritten to run natively via the Carbon API ; many could also be run directly through the
Classic Environment with a reduction in performance . The consumer version of Mac OS X was launched in 2001 with Mac OS X 10.0 . Reviews were variable , with
extensive praise for its sophisticated , glossy Aqua interface but criticizing it for sluggish performance . With Apple 's popularity at a low , the makers of
several classic Mac applications such as FrameMaker and PageMaker declined to develop new versions of their software for Mac OS X .
</item 20>
=== END ITEM id=603aaa01045a48e9 ===

=== ITEM id=297639b0c3bfee02 ===
Gold sentences and facts:
Sentence 0: August or Auguste Brancart (21 July 1851 - 1894?)
  Fact 0.0: August Brancart is also known as Auguste Brancart.
  Fact 0.1: August Brancart was born on 21 July 1851.
  Fact 0.2: The end date given for August Brancart is 1894, with a question mark.
Sentence 1:  He also published work of the Decadent movement such as "Monsieur Vénus" by Rachilde.
  Fact 1.0: Brancart published work of the Decadent movement.
  Fact 1.1: Brancart published "Monsieur Vénus" by Rachilde.
  Fact 1.2: "Monsieur Vénus" by Rachilde is an example of Decadent movement work.
Sentence 2: The Decadent Movement was a late 19th-century artistic and literary movement, centered in Western Europe, that followed an aesthetic ideology of excess and artificiality.
  Fact 2.0: The Decadent Movement was an artistic and literary movement.
  Fact 2.1: The Decadent Movement was a late 19th-century movement.
  Fact 2.2: The Decadent Movement was centered in Western Europe.
  Fact 2.3: The Decadent Movement followed an aesthetic ideology of excess.
  Fact 2.4: The Decadent Movement followed an aesthetic ideology of artificiality.

Retrieved items:
<item 1>
The Exception and the Rule
The Exception and the Rule (in German Die Ausnahme und die Regel) is a short play by German playwright Bertolt Brecht and is one of several "Lehrstücke"
(Teaching plays) he wrote around 1929/30.

 The objective of Brecht's Lehrstücke was that they be taken on tour and performed in schools or in factories to educate the masses about socialist politics.
</item 1>

<item 2>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 2>

<item 3>
Reminiscence of Marie A.
"Reminiscence of Marie A." or "Memory of Marie A." (German: ""Erinnerung an die Marie A."") is a 1920 poem by German poet and playwright Bertold Brecht
(1889-1956) that was first published in his collection "Die Hauspostille" (1927).

 Brecht wrote the poem in his notebook on 21 February 1920 on a train to Berlin.

 The poem is a reminiscence of time spent with a former lover and a kiss beneath a plum tree remembered only because of the memory of a passing white cloud.
</item 3>

<item 4>
Pierrot lunaire (book)
Pierrot lunaire: rondels bergamasques ("Moonstruck Pierrot: bergamask rondels") is a collection of fifty poems published in 1884 by the Belgian poet Albert
Giraud (born Emile Albert Kayenburgh), who is usually associated with the Symbolist Movement.

 The protagonist of the cycle is Pierrot, the comic servant of the French Commedia dell'Arte and, later, of Parisian boulevard pantomime.

 The early 19th-century Romantics, Théophile Gautier most notably, had been drawn to the figure by his Chaplinesque pluckiness and pathos, and by the end of the
century, especially in the hands of the Symbolists and Decadents, Pierrot had evolved into an alter-ego of the artist, particularly of the so-called poète
maudit.

 He became the subject of numerous compositions, theatrical, literary, musical, and graphic.
</item 4>

<item 5>
The Fall (Camus novel)
The Fall (French: La Chute ) is a philosophical novel by Albert Camus.

 First published in 1956, it is his last complete work of fiction.

 Set in Amsterdam, "The Fall" consists of a series of dramatic monologues by the self-proclaimed "judge-penitent" Jean-Baptiste Clamence, as he reflects upon
his life to a stranger.

 In what amounts to a confession, Clamence tells of his success as a wealthy Parisian defense lawyer who was highly respected by his colleagues; his crisis, and
his ultimate "fall" from grace, was meant to invoke, in secular terms, The Fall of Man in the Garden of Eden.

 "The Fall" explores themes of innocence, imprisonment, non-existence, and truth.

 In a eulogy to Albert Camus, existentialist philosopher Jean-Paul Sartre described the novel as "perhaps the most beautiful and the least understood" of Camus'
books.
</item 5>

<item 6>
Decadent movement
The Decadent Movement was a late 19th-century artistic and literary movement, centered in Western Europe, that followed an aesthetic ideology of excess and
artificiality.

 The visual artist Félicien Rops's body of work and Joris-Karl Huysmans's novel "Against Nature" (1884) are considered the prime examples of the decadent
movement.

 It first flourished in France and then spread throughout Europe and to the United States.

 The movement was characterized by self-disgust, sickness at the world, general skepticism, delight in perversion and employment of crude humor and a belief in
the superiority of human creativity over logic and the natural world.
</item 6>

<item 7>
Cult MTL
Cult MTL is an English language arts, culture and news website and monthly print publication, based in Montreal, Quebec, Canada.

 Its first print edition appeared on 7 September 2012.

 It was created only a few months after Montreal's last English-language alternative weekly, "Montreal Mirror", was unceremoniously closed by its parent
company, Quebecor.

 The founding editor's of "Cult MTL" were also involved with the "Mirror".

 In August 2013 the print version of the magazine was started.
</item 7>

<item 8>
Benjamin Franklin Reinhart
Benjamin Franklin Reinhart (1829 – May 3, 1885) was an American painter born near Waynesburg, Pennsylvania, known for his genre, historical, and portrait
paintings. From 1847 to 1850 he studied at the National Academy of Design in New York, spending his summers in Hayesville, Ohio.

 He studied art abroad in Rome, Paris and Düsseldorf for three years (1850 to 1853), traveling throughout the American midwest upon his return producing
historical paintings and portraits.

 From 1859 to 1861 he worked in New Orleans, Louisiana, and then spent his time in London, England, during the American Civil War where he became known for his
genre and religious paintings.

 In the late 1860s he returned to the United States where he lived in Kentucky, spending the following decade living in New York City where he held several
exhibits at The National Academy.

 He died in Philadelphia, Pennsylvania, in 1885.

 Reinhart was also the uncle of artist Charles Stanley Reinhart.
</item 8>

<item 9>
Guillaume Morissette
Guillaume Morissette (born 1984) is a Canadian fiction writer and poet based in Montreal, Quebec.

 His work has frequently been associated with the Alt Lit movement, with Dazed & Confused magazine describing him as "Canada's Alt Lit poster boy."

 He has published stories, poems and essays online and in print, in venues such as "Maisonneuve", "Little Brother", "Broken Pencil", "Shabby Doll House" and
"Thought Catalog", and was listed as one of CBC Books' "Writers to Watch" for 2014.
</item 9>

<item 10>
Herbert Lottman
Herbert Lottman (August 16, 1927, Brooklyn - August 27, 2014, Paris) was an American author who specialized in writing biographies on French subjects.

 An influential biographer, he published 17 biographies, 15 of which were related to French culture, commerce, or politics; including works on Albert Camus,
Colette, Gustave Flaubert, Henri Philippe Pétain, Jules Verne, and the Rothschild banking family of France.

 He wrote that, just before dying, Albert Camus was pledged to marry.

 Camus's estate tried to block his book, partly because of this controversial statement.
</item 10>

<item 11>
Niccolò Barbieri
Niccolò (or Nicolò) Barbieri (Vercelli, 1586 - 1641) was an Italian writer and actor of the commedia dell'arte theatrical genre.

 He was also known as Beltrame di Milano ("Beltrame of Milan") in reference to one of his most popular characters, Beltrame; this was the main character of one
of Barbieri's best known plays, "L'inavertito", which is known to have inspired Moliere's "L'Étourdi ou Les Contretemps" ("The Blunderer").

 Besides popularizing Beltrame, Barbieri is also credited with creating another "commedia dell'arte" mask, Scapino.
</item 11>

<item 12>
Auguste Brancart
August or Auguste Brancart (21 July 1851 - 1894?)

 was a Belgian publisher of pornographic literature, credited with the first publication of "My Secret Life".

 He published translations of English pornography into French and vice versa for English publishers such as Edward Avery.

 He also published work of the Decadent movement such as "Monsieur Vénus" by Rachilde.
</item 12>

<item 13>
Christian de la Mazière
Christian de la Mazière (August 22, 1922 in Tunis – February 15, 2006) was a journalist and member of the Charlemagne Division of the Waffen SS.

 He is known for discussing his role in the documentary "The Sorrow and the Pity" and also wrote a book titled "The Captive Dreamer".

 At the start of the war, he served in the French Army and was later retained in the military of Vichy France until 1942.

 After being discharged, he worked for the fascist newspaper "Le Pays Libre", joining the Charlemagne Division just before the Liberation of Paris in 1944.

 He was taken prisoner in Pomerania by Polish forces in the Red Army.
</item 13>

<item 14>
Søren Kierkegaard
Søren Aabye Kierkegaard ( or ; ] ; 5 May 1813 – 11 November 1855) was a Danish philosopher, theologian, poet, social critic and religious author who is widely
considered to be the first existentialist philosopher.

 He wrote critical texts on organized religion, Christendom, morality, ethics, psychology, and the philosophy of religion, displaying a fondness for metaphor,
irony and parables. Much of his philosophical work deals with the issues of how one lives as a "single individual", giving priority to concrete human reality
over abstract thinking and highlighting the importance of personal choice and commitment.

 He was against literary critics who defined idealist intellectuals and philosophers of his time, and thought that Swedenborg, Hegel, Goethe, Fichte, Schelling,
Schlegel and Hans Christian Andersen were all "understood" far too quickly by "scholars".
</item 14>

<item 15>
The Rebel (book)
The Rebel (French: "L'Homme révolté" ) is a 1951 book-length essay by Albert Camus, which treats both the metaphysical and the historical development of
rebellion and revolution in societies, especially Western Europe.

 Camus relates writers and artists as diverse as Epicurus and Lucretius, Marquis de Sade, Georg Wilhelm Friedrich Hegel, Fyodor Dostoyevsky, Friedrich
Nietzsche, Max Stirner, André Breton, and others in an integrated, historical portrait of man in revolt.

 Examining both rebellion and revolt, which may be seen as the same phenomenon in personal and social frames, Camus examines several 'countercultural' figures
and movements from the history of Western thought and art, noting the importance of each in the overall development of revolutionary thought and philosophy.
</item 15>

<item 16>
Marcel J. Melançon
Marcel J. Mélançon is a Canadian philosopher and scientist.

 He was born in Saint-Barnabé, Quebec, in 1938, and is mostly known for his book on the French philosopher Albert Camus "Albert Camus, An Analysis of his
thought" (Albert Camus.

 Analyse de sa pensée).

 He has mostly worked together with the biologist Richard D. Lambert.
</item 16>

<item 17>
Hermann Brunn
Karl Hermann Brunn (1 August 1862 – 20 September 1939) was a German mathematician, known for his work in convex geometry (see Brunn–Minkowski inequality) and in
knot theory.

 Brunnian links are named after him, as his 1892 article "Über Verkettung" included examples of such links.
</item 17>

<item 18>
Jacques Feyder
Jacques Feyder (] ; 21 July 1885 – 24 May 1948) was a Belgian actor, screenwriter and film director who worked principally in France, but also in the USA,
Britain and Germany.

 He was a leading director of silent films during the 1920s, and in the 1930s he became associated with the style of poetic realism in French cinema.

 He adopted French nationality in 1928.
</item 18>

<item 19>
Maurice Browne
Maurice Browne (12 February 1881 – 21 January 1955), born in Reading, England, was best known as a theater producer in the United States and the UK.

 The Cambridge-educated Browne was also a poet, actor, and theater director.

 He has been credited, along with his then-wife Ellen Van Volkenburg, with being the founder of the Little Theatre Movement in America through his work with the
Chicago Little Theatre.

 Browne and Van Volkenburg went on to found the department of drama at the Cornish School in Seattle in 1918, now Cornish College of the Arts.

 Browne's greatest triumph came in 1929 when he produced "Journey's End", by R. C. Sherriff in London.
</item 19>

<item 20>
Albert Camus
Albert Camus (] ; 7 November 1913 – 4 January 1960) was a French philosopher, author, and journalist.

 His views contributed to the rise of the philosophy known as absurdism.

 He wrote in his essay "The Rebel" that his whole life was devoted to opposing the philosophy of nihilism while still delving deeply into individual freedom.

 He won the Nobel Prize in Literature in 1957.
</item 20>
=== END ITEM id=297639b0c3bfee02 ===
