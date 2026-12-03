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

=== ITEM id=4272c71b8a94de2f ===
Gold sentences and facts:
Sentence 0: The Battle of New Orleans was a series of engagements fought between December 14, 1814 and January 18, 1815, constituting the last major battle of the War of 1812. American combatants, commanded by Major General Andrew Jackson, prevented a much larger British force, commanded by Admiral Alexander Cochrane and General Edward Pakenham, from seizing New Orleans and the vast territory the United States had acquired with the Louisiana Purchase.
  Fact 0.0: The Battle of New Orleans was a series of engagements fought between December 14, 1814 and January 18, 1815.
  Fact 0.1: The Battle of New Orleans was the last major battle of the War of 1812.
  Fact 0.2: American combatants, commanded by Major General Andrew Jackson, prevented a much larger British force from seizing New Orleans.
  Fact 0.3: The British force was commanded by Admiral Alexander Cochrane and General Edward Pakenham.
  Fact 0.4: The British force sought to seize New Orleans and the vast territory the United States had acquired with the Louisiana Purchase.
Sentence 1: The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
  Fact 1.0: The Mother-in-Law Lounge is a live music venue, pub and shrine in New Orleans, Louisiana.
  Fact 1.1: The Mother-in-Law Lounge is dedicated to the memory of rhythm and blues singer Ernie K-Doe.
  Fact 1.2: The Mother-in-Law Lounge is at the downtown river corner of Claiborne Avenue and Columbus Street.
  Fact 1.3: The Mother-in-Law Lounge is in the 7th Ward of New Orleans.
  Fact 1.4: The exterior of the Mother-in-Law Lounge building is decorated with colorful murals.
  Fact 1.5: The murals depict K-Doe and other prominent figures in New Orleans music.
  Fact 1.6: The murals especially depict people who collaborated with K-Doe.
Sentence 2: "Here Come the Girls" is a song written by Allen Toussaint and originally recorded by Ernie K-Doe and released in 1970. It failed to chart at that time.
  Fact 2.0: "Here Come the Girls" is a song written by Allen Toussaint.
  Fact 2.1: "Here Come the Girls" was originally recorded by Ernie K-Doe.
  Fact 2.2: "Here Come the Girls" was released in 1970.
  Fact 2.3: "Here Come the Girls" failed to chart at that time.

Retrieved items:
<item 1>
Royal Dublin Fusiliers
The Royal Dublin Fusiliers was an Irish infantry Regiment of the British Army created in 1881, one of eight Irish regiments raised and garrisoned in Ireland,
with its home depot in Naas. The Regiment was created by the amalgamation of two British Army regiments in India, the Royal Bombay Fusiliers and Royal Madras
Fusiliers, with Dublin and Kildare militia units as part of the Childers Reforms that created larger regiments and linked them with "Regimental Districts". Both
regular battalions of the Regiment fought in the Second Boer War. In the First World War, a further six battalions were raised and the regiment saw action on
the Western Front, the Mediterranean, and the Middle East. In the course of the war three Victoria Cross were awarded.
</item 1>

<item 2>
Irish Tour '74 (film)
Irish Tour '74 is a film directed by Tony Palmer. It documents Rory Gallagher's tour of Ireland in 1974. Gallagher toured at a time of great political turmoil
and violence. Gallagher's band at the time was Gerry McAvoy on bass guitar, Lou Martin on keyboards and Rod de'Ath on drums.
</item 2>

<item 3>
Richard Taylor (colonel)
Taylor was born in Orange County, Virginia in 1744 to Zachary Taylor and Elizabeth Lee. He was a graduate of the College of William and Mary. In 1769 he
explored the Ohio River and Mississippi River with his older brother, Hancock Taylor, travelling from Pittsburgh to New Orleans.
</item 3>

<item 4>
Battle of Bunker Hill
Battle of Bunker Hill Part of the American Revolutionary War Death of General Warren at the Battle of Bunker Hill by John Trumbull Date June 17, 1775 Location
Charlestown, Massachusetts 42 ° 22 ′ 34.9 ''N 71 ° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Coordinates: 42 ° 22 ′ 34.9 ''N 71
° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Result Pyrrhic British victory Territorial changes British capture Charlestown
Peninsula Belligerents United Colonies Connecticut Massachusetts New Hampshire Rhode Island Great Britain Commanders and leaders William Prescott Israel Putnam
Joseph Warren † John Stark William Howe Thomas Gage Sir Robert Pigot James Abercrombie † Henry Clinton Samuel Graves John Pitcairn † Strength ~ 2,400 3,000 +
Casualties and losses 115 killed,
</item 4>

<item 5>
Liam Garrigan
Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage
Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is
best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last
Knight.
</item 5>

<item 6>
Living Loud
Living Loud was a recording project featuring bass player and songwriter Bob Daisley, Uriah Heep drummer Lee Kerslake, guitarist Steve Morse of Deep Purple and
Cold Chisel singer Jimmy Barnes. Deep Purple keyboards player Don Airey made a guest appearance.
</item 6>

<item 7>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Adeel Akhtar as Mohammed Tim Pigott - Smith as Sir Henry Ponsonby
Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as Miss Phipps Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur
Bigge Julian Wadham as Alick Yorke Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury
</item 7>

<item 8>
Mansell Richard James
Captain Mansell Richard James (18 June 1893 – c. 2 June 1919) was a Canadian-born World War I flying ace credited with 11 confirmed aerial victories. He
disappeared after setting a postwar aviation record for prize money, and was the object of repeated searches throughout the years.
</item 8>

<item 9>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 9>

<item 10>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 10>

<item 11>
Play the Game (song)
"Play the Game" is a song by British rock band Queen, written by Freddie Mercury. It is the first track on the first side of their 1980 album "The Game". It
also appears on their "Greatest Hits" album. The single was a hit in the UK, reaching #14 in the charts, and in the US it peaked at #42.
</item 11>

<item 12>
Here Come the Girls (song)
"Here Come the Girls" is a song written by Allen Toussaint and originally recorded by Ernie K-Doe and released in 1970. It failed to chart at that time.
</item 12>

<item 13>
The Goodies
The Goodies are a trio of British comedians: Tim Brooke-Taylor, Graeme Garden, and Bill Oddie. They wrote for and performed in their eponymous television comedy
show during the 1970s and early 1980s, combining sketches and situation comedy.
</item 13>

<item 14>
Shirley Abicair
Shirley Abicair was born in Melbourne, Victoria, Australia. Some sources show her year of birth as 1935, but a contemporary account shows she was 23 or 24 on
arrival in Britain and, as she had completed tertiary studies in Australia, the earlier date seems more likely. She was the only daughter of a Wing Commander in
the RAAF.
</item 14>

<item 15>
Dad's Army
The show's theme tune, ``Who do you think you are kidding, Mr Hitler? ''was Jimmy Perry's idea, intended as a gentle pastiche of wartime songs. It was the only
pastiche in the series, as the other music used was contemporary to the 1940s. Perry wrote the lyrics himself and composed the music with Derek Taverner. Perry
persuaded one of his childhood idols, wartime entertainer Bud Flanagan, to sing the theme for 100 guineas. Flanagan died less than a year after the recording.
At the time it was widely believed to be a wartime song.
</item 15>

<item 16>
Alfred, Lord Tennyson
The Right Honourable The Lord Tennyson FRS Alfred Tennyson, 1st Baron Tennyson, by George Frederic Watts (1817 - 1904) 6 August 1809 Somersby, Lincolnshire,
England 6 October 1892 (1892 - 10 - 06) (aged 83) Lurgashall, Sussex, England Resting place Westminster Abbey Occupation Poet Laureate (1850 - 1892) Alma mater
Trinity College, Cambridge (no degree) Literary movement Victorian Spouse Emily Sellwood (m. 1850) Children Hallam Tennyson, 2nd Baron Tennyson Hon. Lionel
Tennyson
</item 16>

<item 17>
Queen (band)
Their performance at 1985's Live Aid is ranked among the greatest in rock history by various music publications, with a 2005 industry poll ranking it the best.
In 1991, Mercury died of bronchopneumonia, a complication of AIDS, and Deacon retired in 1997. Since then, May and Taylor have occasionally performed together,
including with Paul Rodgers (2004–09) and with Adam Lambert (since 2011). In November 2014, Queen released a new album, Queen Forever, featuring vocals from the
late Mercury.
</item 17>

<item 18>
Charles Edmund Nugent
Nugent served in the naval brigade in the invasions of Martinique, Saint Lucia, and Guadaloupe during the French Revolutionary Wars and, when William Cornwallis
assumed command of the blockade of Brest, Nugent was selected to serve as his Captain of the Fleet during the Napoleonic Wars. He never commanded any fleet or
naval station but did rise to the highest rank in the Navy.
</item 18>

<item 19>
List of How I Met Your Mother characters
Played by Britney Spears; appears in ``Ten Sessions ''and`` Everything Must Go''. Abby is Stella's receptionist. Very energetic and scatterbrained, she
developed an obsessive crush on Ted while he was pursuing Stella. Barney ended up sleeping with her. It was announced Spears would appear on the show in March
2008; most critics complimented her acting in ``Ten Sessions '', with Segel noting that she improvised a few`` really good'' lines. However, her scenes in
``Everything Must Go ''were described as`` rushed and awkward'', and her character as ``silly ''. An article in Bustle ranked her top in a list of guest stars
on How I Met Your Mother.
</item 19>

<item 20>
Distant Drums (song)
"Distant Drums" is a song which provided US singer Jim Reeves with his only UK No. 1 hit – albeit posthumously – in the United Kingdom in 1966, some two years
after his death in a plane crash on 31 July 1964. The song remained in the UK Singles Chart for 45 weeks. The single also topped the US country chart for four
weeks, becoming his most successful posthumous single.
</item 20>

<item 21>
Herbert (Family Guy)
John Herbert Family Guy character First appearance ``To Love and Die in Dixie ''Created by Seth MacFarlane Voiced by Mike Henry Information Full name John
Herbert Gender Male Occupation U.S Army Air force pilot in World War II Nationality American
</item 21>

<item 22>
Iron Maiden
Iron Maiden were formed on Christmas Day in 1975 by bassist Steve Harris shortly after he left his previous group, Smiler. Harris attributes the band's name to
a film adaptation of The Man in the Iron Mask from the novel by Alexandre Dumas, the title of which reminded him of the iron maiden torture device. After months
of rehearsal, Iron Maiden made their debut at St. Nicks Hall in Poplar on 1 May 1976, before taking up a semi-residency at the Cart and Horses Pub in Maryland
Point, Stratford.
</item 22>

<item 23>
William Shakespeare
William Shakespeare was the son of John Shakespeare, an alderman and a successful glover (glove-maker) originally from Snitterfield, and Mary Arden, the
daughter of an affluent landowning farmer. He was born in Stratford-upon-Avon and baptised there on 26 April 1564. His actual date of birth remains unknown, but
is traditionally observed on 23 April, Saint George's Day. This date, which can be traced to a mistake made by an 18th-century scholar, has proved appealing to
biographers because Shakespeare died on the same date in 1616. He was the third of eight children, and the eldest surviving son.
</item 23>

<item 24>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first governor - general during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Monarch of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 24>

<item 25>
Alan Green (politician)
Green was educated at Brighton College and the University of London. In 1935 he joined a Blackburn manufacturer as a manager, and became a company director and
a member of a firm of textile engineers. He volunteered for the British Army at the outbreak of World War II and was commissioned into the Royal Artillery in
1942, serving in the Middle East and attaining the rank of Major.
</item 25>

<item 26>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 26>

<item 27>
Gavin Bradley
Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto who has worked with artists like Nelly Furtado, Tori Amos and Jane
Siberry. Fusing acoustic and electronic elements, his work is identifiable for its signature "warm" piano sound and live strings mixed with filtered
synthesizers and other electronic manipulations . Besides production, Bradley is a solo recording artist. His debut album 'Deep Freeze' was released on UMI
Records in 2006.
</item 27>

<item 28>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 28>

<item 29>
George Crockett Strong
George Crockett Strong (October 16, 1832 – July 30, 1863) was a Union brigadier general in the American Civil War.
</item 29>

<item 30>
George VI
In May and June 1939, the King and Queen toured Canada and the United States. From Ottawa, the royal couple were accompanied throughout by Canadian Prime
Minister William Lyon Mackenzie King, to present themselves in North America as King and Queen of Canada. George was the first reigning monarch of Canada to
visit North America, although he had been to Canada previously as Prince Albert and as Duke of York. Both Governor General of Canada Lord Tweedsmuir and
Mackenzie King hoped that the King's presence in Canada would demonstrate the principles of the Statute of Westminster 1931, which gave full sovereignty to the
British Dominions. On 19 May, George VI personally accepted and approved the Letter of Credence of the new U.S. Ambassador to Canada, Daniel Calhoun Roper; gave
Royal Assent to nine parliamentary bills; and ratified two international treaties with the Great Seal of Canada. The official royal tour historian, Gustave
Lanctot, wrote "the Statute of Westminster had assumed full reality" and George gave a speech emphasising "the free and equal association of the nations of the
Commonwealth".
</item 30>

<item 31>
Billy Hill (band)
Billy Hill was an American country music group founded by singer/songwriter/guitarists Dennis Robbins, Bob DiPiero and John Scott Sherrill, along with Reno
Kling (bass guitar) and Martin Parker (drums). Before the group's foundation, Robbins had been a member of The Rockets (later The Detroit Wheels), and Kling
played bass for Steve Earle. Sherrill and Robbins alternated as lead vocalists, but credited the frontman role to a fictional character named Billy Hill and
wrote a biography on the character.
</item 31>

<item 32>
Battle of Bunker Hill
The battle was a tactical victory for the British, but it proved to be a sobering experience for them, involving many more casualties than the Americans had
incurred, including a large number of officers. The battle had demonstrated that inexperienced militia were able to stand up to regular army troops in battle.
Subsequently, the battle discouraged the British from any further frontal attacks against well defended front lines. American casualties were comparatively much
fewer, although their losses included General Joseph Warren and Major Andrew McClary, the final casualty of the battle.
</item 32>

<item 33>
The Machine Gunners
The Machine Gunners is a children's historical novel by Robert Westall, published by Macmillan in 1975. Set in northeastern England shortly after the Battle of
Britain (February 1941), it features children who find a crashed German aircraft with a machine gun and ammunition; they build a fortress and capture and
imprison a German gunner. The author also wrote a play based on the book, and others have adapted it for television and radio. A sequel, "Fathom Five", set two
years later, was published in 1979.
</item 33>

<item 34>
Here Comes the Hotstepper
``Here Comes the Hotstepper ''is a song co-written and recorded by Jamaican dancehall artist Ini Kamoze. It was released as the lead single from his 1994 album
Here Comes the Hotstepper.
</item 34>

<item 35>
Terry Nelson (musician)
Terry Nelson Skinner (born August 24, 1947) was an American disc jockey from Russellville, Alabama, United States. Together with a group of studio musicians,
Nelson released a single in 1971 under the name C. Company featuring Terry Nelson. The single, entitled "Battle Hymn of Lt. Calley", was a spoken-word recording
with a musical background which defended William Calley and the incident at My Lai, for which Calley was court-martialed in 1970-71. Originally issued on a
small local label, Quickit Records, it was reissued nationally on Plantation Records in April 1971. The single reached No. 37 on the "Billboard" Hot 100 charts
and No. 49 on Hot Country Songs.
</item 35>

<item 36>
Lady Godiva Rides Again
The film is most notable for the presence of actresses who were later to become famous. Diana Dors, who appears as a beauty queen, was later marketed as the
film's star. It also features Joan Collins in her film debut as an uncredited beauty contestant. Ruth Ellis, the last woman to be executed in England, also
appears as an uncredited beauty queen. Ruth, who was four months pregnant at the time, had dyed her hair black and had styled it into a bob.
</item 36>

<item 37>
Cecil Noble
He was 23 years old, and an Acting Corporal in the 2nd Battalion, The Rifle Brigade (Prince Consort's Own), British Army during the First World War when the
following deed took place for which he was awarded the Victoria Cross.
</item 37>

<item 38>
The X Factor (British series 7)
For their qualifying song, and their first as a group, at judges' houses, One Direction sang an acoustic version of ``Torn ''. In week 1 of the live shows, they
performed`` Viva la Vida'' and were safe for the week. Week 2 was ``Musical Heroes ''and One Direction sang`` My Life Would Suck Without You'', which received
positive comments from the judges; Minogue called them ``five heartthrobs ''and praised their performance, Cole called them`` cute'', and Cowell said ``You are
the most exciting pop band in the country right now. ''They sang`` Nobody Knows'' in week 3 and ``Total Eclipse of the Heart ''in week 4. In week 4, girl band
Belle Amie were eliminated, leaving One Direction as Cowell's last remaining act. They sang`` Kids in America'' in week 5, ``Something About the Way You Look
Tonight ''in week 6, and`` All You Need Is Love'' in week 7. They were safe each week, never once being in the bottom two.
</item 38>

<item 39>
Lyall Stuart Scott
Lyall Stuart Scott was educated at the High School of Glasgow and Strathallan School, Perthshire; graduating from the University of Glasgow in 1943. Thereafter,
he joined the Royal Army Medical Corps, serving in Italy and Austria, where he was appointed Deputy Assistant Director of Medical Services for the Eighth Army.
</item 39>

<item 40>
BBC Sessions (Rory Gallagher album)
BBC Sessions is a blues rock album by Rory Gallagher, released in 1999. The album was compiled from live recordings made at the BBC by Gallagher's brother Dónal
and released posthumously.
</item 40>

<item 41>
Jim Cornelison
James Cornelison (born June 20, 1964) is a professional singer who sings ``The Star - Spangled Banner ''and`` O Canada'' at the beginning of home games for the
Chicago Blackhawks and he is accompanied by organist Frank Pellico. Cornelison started singing the anthem for the Blackhawks part - time in 1996; he has been
singing the national anthem for the Blackhawks full - time since 2007. He has also performed the anthem before Chicago Bears home games at Soldier Field during
the 2010 - 11 NFL playoffs, as well as the 2011 season opener against the Atlanta Falcons, which fell on the tenth anniversary of the September 11 attacks.
</item 41>

<item 42>
James Cottriall
James Cottriall (born 1 January 1986, Stratford upon Avon) is an English musician, currently living in Los Angeles, California. He became famous throughout
Austria with the success of his first single, "Unbreakable", which spent twenty weeks in the Austrian top 40 charts in summer 2010. "Unbreakable" was nominated
for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
</item 42>

<item 43>
The Best of British £1 Notes
The Best of British £1 Notes is a compilation album and DVD by John Lydon showing his work not only with the Sex Pistols and Public Image Ltd (PiL) but also as
a solo artist and collaborator and features "The Rabbit Song", a new song from his as yet unreleased second solo album. It was released by EMI and Virgin
Records.
</item 43>

<item 44>
Chasing Cars
The song was featured in the 2016 documentary Holy Hell about the 1980s West Hollywood cult Buddhafield and its allegedly manipulative and abusive leader. The
song plays on toward the end of the documentary as ex-members of the cult are seen dancing in a field and while crying. The song is referenced by Ed Sheeran in
his song ``All of the Stars ''. Grey's Anatomy Season 7, Episode 18,`` Song Beneath the Song'', featured characters singing ``Chasing Cars ''in a musical
episode.
</item 44>

<item 45>
When I'm Sixty-Four
Paul McCartney -- lead and backing vocals, bass guitar, piano John Lennon -- backing vocals, lead guitar George Harrison -- backing vocals, guitar Ringo Starr
-- drums, tubular bells Robert Burns, Henry MacKenzie, Frank Reidy -- two clarinets, bass clarinet
</item 45>

<item 46>
Donald Stewart (actor)
Donald Stewart (19101966) was an American actor and singer who settled and worked in the United Kingdom. After training at the American Academy of Dramatic Arts
and several appearances in Broadway musicals (including ""), Stewart moved to England. He performed in revue, and became a leading man in several British films
of the 1940s including "The Peterville Diamond" (1942) and "One Exciting Night" (1944). During the 1950s he appeared in character roles in films and
increasingly on television. He was married to the actress Renée Houston, whom he met filming "Fine Feathers" (1937).
</item 46>

<item 47>
Governor-General of India
Upon independence in August 1947, the title of Viceroy was abolished. The representative of the British Sovereign became known once again as the Governor -
General. C. Rajagopalachari became the only Indian Governor - General. However, once India acquired independence, the Governor - General's role became almost
entirely ceremonial, with power being exercised on a day - to - day basis by the Indian cabinet. After the nation became a republic in 1950, the President of
India continued to perform the same functions.
</item 47>

<item 48>
Sir Gregory Parsloe
Sir Gregory Parsloe-Parsloe, 7th Baronet is a fictional character from the Blandings stories of P. G. Wodehouse. The seventh Baronet, who resides at Matchingham
Hall, he is the son of the Very Reverend Dean Parsloe-Parsloe and is the rival and enemy of Lord Emsworth, master of Blandings Castle.
</item 48>

<item 49>
Graeme Goodall
Graeme Goodall (1932 – 3 December 2014) was an Australian recording engineer and record label owner who was a key figure in the early days of Jamaica's
recording industry, constructing several of the Island's studios, co-founding Island Records, and operating other labels in the United Kingdom releasing
Jamaican music.
</item 49>

<item 50>
Charlie Quirke
Charlie Quirke is a British actor, best known for playing Travis Stubbs in the ITV sitcom Birds of a Feather.
</item 50>

<item 51>
Mama's Little Girl
"Mama's Little Girl" is a song by Paul McCartney that was taped in March 1972 during the "Red Rose Speedway" recording sessions.
</item 51>

<item 52>
Thomas Plunkett
Thomas Plunkett (1841 - March 10, 1885) was a color bearer during the American Civil War. He carried the banner of the 21st Regiment Massachusetts Volunteer
Infantry at the Battle of Fredericksburg when a cannon blast took away both of his arms and wounded him in the chest. He pressed the flag against his chest with
what remained of his arms and continued until one of the color guard took the flag from him so he could retire. Both of his arms were eventually amputated, and
it would take another two years for him to recover. For his actions during the battle Plunkett received the Medal of Honor. Battery Plunkett, a battery of two
4-inch rapid firing guns at Fort Warren on Georges Island in Boston Harbor (MA), was completed in 1899 and named in his honor.
</item 52>

<item 53>
Siege of Boston
In November 1775, Washington sent the 25 - year - old bookseller - turned - soldier Henry Knox to bring to Boston the heavy artillery that had been captured at
Fort Ticonderoga. In a technically complex and demanding operation, Knox brought many cannons to the Boston area by January 1776. In March 1776, these artillery
fortified Dorchester Heights (which overlooked Boston and its harbor), thereby threatening the British supply lifeline. The British commander William Howe saw
the British position as indefensible and withdrew the British forces in Boston to the British stronghold at Halifax, Nova Scotia, on March 17 (celebrated today
as Evacuation Day).
</item 53>

<item 54>
Julius Caesar's invasions of Britain
In the course of his Gallic Wars, Julius Caesar invaded Britain twice: in 55 and 54 BC. The first invasion, in late summer, was unsuccessful, gaining the Romans
little else besides a beachhead on the coast of Kent. The second invasion achieved more: the Romans installed a king, Mandubracius, who was friendly to Rome,
and they forced the submission of Mandubracius's rival, Cassivellaunus. No territory was conquered and held for Rome; instead, all Roman - occupied territory
was restored to the allied Trinovantes, along with the promised tribute of the other tribes in what is now eastern England.
</item 54>

<item 55>
George Matthews (musician)
George Matthews (sometimes listed as Georges) (September 23, 1912 in Dominica, British West Indies – June 28, 1982 in New York City) was a jazz trombonist.
</item 55>

<item 56>
Philip Maud
Brigadier General Philip Maud CMG, CBE (8 August 1870 – 28 February 1947) was an English officer of the British Army, who is most notable for setting the "Maud
Line", an imaginary border in Kenya, which set the original position of the disputed Ilemi Triangle. Maud is also celebrated in the field of rugby union playing
international rugby for England, and in the 1890/91 season became one of the original members of the Barbarians Football Club.
</item 56>

<item 57>
Men Behaving Badly
Men Behaving Badly is a British sitcom that was created and written by Simon Nye. It follows the lives of Gary Strang (Martin Clunes) and his flatmates Dermot
Povey (Harry Enfield; series 1 only) and Tony Smart (Neil Morrissey; series 2 onwards). It was first broadcast on ITV in 1992. A total of six series were made,
along with a Christmas special and a trilogy of episodes that make up the feature length "last orders".
</item 57>

<item 58>
The X Factor (British series 7)
They were safe each week, never once being in the bottom two. For weeks 8 and 9, they performed ``Summer of 69 ''and`` You Are So Beautiful'' in week 8 and
``Only Girl (in the World) ''and`` Chasing Cars'' in week 9. They were safe both times, making it to the final live show, being the first ever manufactured
group to do so. In week 10, they performed ``Your Song ''. After performing`` Torn'' in the final, One Direction finished in third place behind runner - up
Rebecca Ferguson and winner Matt Cardle.
</item 58>

<item 59>
The Beatles
The Beatles were an English rock band formed in Liverpool in 1960. With members John Lennon, Paul McCartney, George Harrison and Ringo Starr, they became widely
regarded as the foremost and most influential act of the rock era. Rooted in skiffle, beat and 1950s rock and roll, the Beatles later experimented with several
musical styles, ranging from pop ballads and Indian music to psychedelia and hard rock, often incorporating classical elements and unconventional recording
techniques in innovative ways. In 1963 their enormous popularity first emerged as ``Beatlemania ''; as the group's music grew in sophistication, led by primary
songwriters Lennon and McCartney, the band were integral to pop music's development into an art form and came to be perceived as an embodiment of the ideals
shared by the counterculture of the 1960s.
</item 59>

<item 60>
Bodyguard (British TV series)
Bodyguard Genre Drama Political thriller Created by Jed Mercurio Written by Jed Mercurio Directed by Thomas Vincent John Strickland Starring Richard Madden
Keeley Hawes Composer (s) Ruth Barrett Ruskin Williamson Country of origin United Kingdom Original language (s) English No. of series No. of episodes 6 (list of
episodes) Production Executive producer (s) Simon Heath Jed Mercurio Elizabeth Kilgarriff Producer (s) Priscilla Parish Eric Coulter Production location (s)
London, UK Cinematography John Lee Editor (s) Steve Singleton (ep 1 -- 3) Andrew John McClelland (ep 4 -- 6) Running time 56 -- 75 minutes Production company
(s) World Productions Distributor ITV Studios Global Entertainment Release Original network BBC One Picture format 1080i Audio format Stereo Original release 26
August 2018 (2018 - 08 - 26) -- present External links BBC Website Production website
</item 60>

<item 61>
William Stephen Raikes Hodson
William Stephen Raikes Hodson (19 March 1821 – 11 March 1858) was a British leader of irregular light cavalry during the Indian Rebellion of 1857, commonly
referred to as the Indian Mutiny or the Sepoy Mutiny. He was known as "Hodson of Hodson's Horse".
</item 61>

<item 62>
Strange Little Girl
"Strange Little Girl" by the Stranglers was released in the UK in 1982 as their last single while signed to Liberty Records (part of EMI). By the time of
release, the band had already decided to leave the label for Epic Records, and this last single was part of the severance deal, along with the compilation
album, "The Collection 1977-1982".
</item 62>

<item 63>
Queen (band)
Before forming Queen, Brian May and Roger Taylor had played together in a band named Smile. Freddie Mercury (then known by his birth name of Farrokh "Freddie"
Bulsara) was a fan of Smile and encouraged them to experiment with more elaborate stage and recording techniques. Mercury joined the band in 1970, suggested
"Queen" as a new band name, and adopted his familiar stage name. John Deacon was recruited prior to recording their eponymous debut album in 1973. Queen first
charted in the UK with their second album, Queen II, in 1974, but it was the release of Sheer Heart Attack later that year and A Night at the Opera in 1975
which brought them international success. The latter featured "Bohemian Rhapsody", which stayed at number one in the UK for nine weeks and popularised the music
video. Their 1977 album, News of the World, contained "We Will Rock You" and "We Are the Champions", which have become anthems at sporting events. By the early
1980s, Queen were one of the biggest stadium rock bands in the world.
</item 63>

<item 64>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Tim Pigott - Smith as Sir Henry Ponsonby Adeel Akhtar as Mohammed
Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury Julian Wadham as Alick Yorke Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as
Miss Phipps Jonathan Harden as The Kaiser Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur Bigge Sukh Ojla as Mrs. Karim
</item 64>

<item 65>
Arthur William Garnett
Arthur William Garnett (1829–1861) was an English military and civil engineer in India from the time of the Second Anglo-Sikh War until just after the Indian
Rebellion of 1857.
</item 65>

<item 66>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 66>

<item 67>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 67>

<item 68>
John William Sayer
He was 38 years old, and a Lance Corporal in the 8th Battalion, The Queen's (Royal West Surrey Regiment), British Army during the First World War when the
following deed took place for which he was awarded the VC.
</item 68>

<item 69>
Raglan Squire
Raglan Squire, the eldest son of the poet and critic J C (later Sir John) Squire, was born in London and educated at Blundell's School in Tiverton and at St
John's College, Cambridge to read Architecture. Upon graduation Rag spent a year working on building sites, followed by four years working in architects'
offices and studying part-time for his RIBA exams at the Regent Street Polytechnic's evening classes in the early 1930s.
</item 69>

<item 70>
Dave Sharp
Dave Sharp (born 28 January 1959) is an English guitarist who co-founded, along with Mike Peters, the Welsh punk/new wave band The Alarm.
</item 70>

<item 71>
Live in the UK 2008
Live in the UK 2008 is a live album by American rock band Paramore. The album is limited edition, with only a small number released featuring 3 live
performances in Manchester, Brixton and Birmingham. It is believed that only 1000 copies of this release were made. Originally, there was going to be an option
at each of the concerts to choose which live album could be bought. This was changed to only the Manchester live album being available at each of the dates.
Brixton and Birmingham live albums had to be bought by February 5.
</item 71>

<item 72>
Charles Goring, 2nd Earl of Norwich
Charles Goring, 2nd Earl of Norwich (1615 – 3 March 1671) was an English soldier and aristocrat, the second son of Sir George Goring. Like his father and
brother, he fought for the King in the English Civil War, being colonel of a regiment of horse at the Battle of Langport in 1645. After the death of his elder
brother, General Lord Goring in 1658, he was styled Lord Goring. He married Alice, relict of Thomas Baker esquire of Forest House (afterwards named Goring
House), in Leyton, Essex, the eldest daughter of Robert Leman of Brightwell, Suffolk in 1659, and inherited his father's estate and titles in 1663. The 2nd Earl
died without issue in 1671 and all his titles became extinct. His tomb is in the Parish Church of St Mary the Virgin, Leyton, then in the county of Essex.
</item 72>

<item 73>
Anna (Go to Him)
John Lennon -- vocals, acoustic rhythm guitar Paul McCartney -- bass, backing vocals George Harrison -- lead guitar, backing vocals Ringo Starr -- drums
</item 73>

<item 74>
Royal Edinburgh Military Tattoo
The first public military tattoo in Edinburgh was entitled ``Something About a Soldier ''and took place at the Ross Bandstand, Princes Street Gardens, in 1949.
The first official Edinburgh Military Tattoo was held in 1950 with eight items in the programme. It drew some 6,000 spectators seated in simple bench and
scaffold structures around the north, south, and east sides of the Edinburgh Castle esplanade. In 1952, the capacity of the stands was increased to accommodate
a nightly audience of 7,700, allowing 160,000 to watch the multiple live performances.
</item 74>

<item 75>
Let It Be
The master take was recorded on 31 January 1969, as part of the ``Apple studio performance ''for the project. McCartney played Blüthner piano, Lennon played six
- string electric bass (replaced by McCartney's own bass part on the final version at the behest of George Martin), George Harrison and Ringo Starr assumed
their conventional roles, on guitar and drums respectively, and Billy Preston contributed on organ. This was one of two performances of`` Let It Be'' that day.
The first version, designated take 27 - A, would serve as the basis for all officially released versions of the song. The other version, take 27 - B, was
performed as part of the ``live studio performance '', along with`` Two of Us'' and ``The Long and Winding Road ''. This performance, in which Lennon and
Harrison harmonised with McCartney's lead vocal and Harrison contributed a subdued guitar solo, can be seen in the film Let It Be.
</item 75>

<item 76>
Union Jack
The origins of the earlier flag of Great Britain date back to 1606. James VI of Scotland had inherited the English and Irish thrones in 1603 as James I, thereby
uniting the crowns of England, Scotland, and Ireland in a personal union, although the three kingdoms remained separate states. On 12 April 1606, a new flag to
represent this regal union between England and Scotland was specified in a royal decree, according to which the flag of England (a red cross on a white
background, known as St George's Cross), and the flag of Scotland (a white saltire on a blue background, known as the Saltire or St Andrew's Cross), would be
joined together, forming the flag of England and Scotland for maritime purposes. King James also began to refer to a ``Kingdom of Great Britaine '', although
the union remained a personal one.
</item 76>

<item 77>
I Saw Her Standing There
Paul McCartney -- lead vocals, bass, handclaps John Lennon -- rhythm guitar, harmony vocals, handclaps George Harrison -- lead guitar, handclaps Ringo Starr --
drums, handclaps
</item 77>

<item 78>
George Wickham
George Wickham Gender Male Occupation Officer in Colonel Forster's regiment. Income Less than 100 pounds a year. Family Spouse (s) Lydia Bennet Romantic
interest (s) Georgiana Darcy Elizabeth Bennet Mary King
</item 78>

<item 79>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 79>

<item 80>
Neil Reid
Neil Reid (born 1959) is a Scottish former child singing star, winner of ITV's Opportunity Knocks, and the holder of the title youngest person to reach number
one on the UK Albums Chart.
</item 80>

<item 81>
Since You Been Gone
Rainbow's cover version, released in 1979 with Graham Bonnet on lead vocals, was a Top 10 single in the United Kingdom and was named the 82nd best hard rock
song of all time by VH1. Rainbow's version was used in a 2009 T - Mobile advertisement filmed at Liverpool Street station in London, England.
</item 81>

<item 82>
Lesley Joseph
Lesley Diana Joseph (born 14 October 1945) is an English actress and broadcaster, known for playing Dorien Green in the television sitcom Birds of a Feather
from 1989 to 1998, and again since 2014. Other television credits include Absurd Person Singular (1985) and Night and Day (2001 -- 03). Her stage roles include
UK touring productions of Thoroughly Modern Millie (2005), Calendar Girls (2011) and Annie (2015). In 2018, she was nominated for the Olivier Award for Best
Supporting Actress in a Musical, for the original West End production of Young Frankenstein.
</item 82>

<item 83>
By Your Side (James Cottriall song)
"By Your Side" is a song by the English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital
download on 20 May 2011. It entered the Austrian Singles Chart at number 31, and has peaked to number 24. The song was produced by Doug Petty.
</item 83>

<item 84>
David Ferguson Hunter
Hunter was 26 years old, and a corporal in the 1/5th Battalion, The Highland Light Infantry, British Army during the First World War when the following deed
took place for which he was awarded the VC on 23 October 1918.
</item 84>

<item 85>
Great Britain
After the Anglo - Saxon period, Britain was used as a historical term only. Geoffrey of Monmouth in his pseudohistorical Historia Regum Britanniae (c. 1136)
refers to the island as Britannia major (``Greater Britain ''), to distinguish it from Britannia minor (`` Lesser Britain''), the continental region which
approximates to modern Brittany, which had been settled in the fifth and sixth centuries by migrants from Britain. The term Great Britain was first used
officially in 1474, in the instrument drawing up the proposal for a marriage between Cecily the daughter of Edward IV of England, and James the son of James III
of Scotland, which described it as ``this Nobill Isle, callit Gret Britanee ''. It was used again in 1604, when King James VI and I styled himself`` King of
Great Brittaine, France and Ireland''.
</item 85>

<item 86>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first Governor - General during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Emperor of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 86>

<item 87>
Pack Up Your Troubles in Your Old Kit-Bag
``Pack Up Your Troubles in Your Old Kit - Bag, and Smile, Smile, Smile ''is the full name of a World War I marching song, published in 1915 in London. It was
written by Welsh songwriter George Henry Powell under the pseudonym of`` George Asaf'', and set to music by his brother Felix Powell.
</item 87>

<item 88>
Queen (band)
In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on
his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and
the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to
replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and
Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to
the celebrated performance at the 1985 Live Aid concert.
</item 88>

<item 89>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 89>

<item 90>
Jack Thomas Counter
He was 19 years old, and a private in the 1st Battalion, The King's (Liverpool) Regiment, British Army during the First World War when the following deed took
place for which he was awarded the VC.
</item 90>

<item 91>
Brown Eyed Girl
"Brown Eyed Girl" is a song by Northern Irish singer and songwriter Van Morrison. Written by Morrison and recorded in March 1967 for Bang Records owner and
producer Bert Berns, it was released as a single in June 1967 on the Bang label, peaking at number 10 on the "Billboard" Hot 100. It featured the Sweet
Inspirations singing back-up vocals and is considered to be Van Morrison's signature song. "Brown Eyed Girl" has remained a staple on classic rock radio, and
has been covered by hundreds of bands over the decades.
</item 91>

<item 92>
Henry Havelock
Major General Sir Henry Havelock KCB (5 April 1795 – 24 November 1857) was a British general who is particularly associated with India and his recapture of
Cawnpore during the Indian Rebellion of 1857 (First War of Independence, Sepoy Mutiny).
</item 92>

<item 93>
Up the Elephant and Round the Castle
Up the Elephant and Round the Castle is a British television sitcom, which aired from 1983 to 1985, and was produced by Thames Television for the ITV network.
Starring comedian Jim Davidson, who played the role of Jim London, the show spawned a sequel, "Home James!", which was also made by Thames. "Home James" ran
from 1987 to 1990. "Up the Elephant and Round the Castle" also gave early exposure to Anita Dobson.
</item 93>

<item 94>
Gerry McAvoy
John Gerrard McAvoy (born 19 December 1951) is a Northern Irish blues rock bass guitarist. He played with blues rock musician Rory Gallagher between 1970 and
1991, and then with Nine Below Zero until 2011.
</item 94>

<item 95>
Battle of Stoney Creek
Battle of Stoney Creek Part of the War of 1812 Battle of Stoney Creek as portrayed by C.W. Jefferys Date 6 June 1813 Location present day Stoney Creek, Ontario
Result British victory Belligerents United Kingdom United States Commanders and leaders John Vincent John Harvey John Chandler (WIA) (POW) William H. Winder
(POW) Strength 700 3,400 of which 1,328 engaged Casualties and losses 23 killed 136 wounded 52 captured 3 missing 16 killed 38 wounded 100 captured
</item 95>

<item 96>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 96>

<item 97>
Battle of Bunker Hill
The battle was a tactical, though somewhat Pyrrhic victory for the British, as it proved to be a sobering experience for them, involving many more casualties
than the Americans had incurred, including a large number of officers. The battle had demonstrated that inexperienced militia were able to stand up to regular
army troops in battle. Subsequently, the battle discouraged the British from any further frontal attacks against well defended front lines. American casualties
were comparatively much fewer, although their losses included General Joseph Warren and Major Andrew McClary, the final casualty of the battle.
</item 97>

<item 98>
John Bell (Scottish actor)
John Bell (born October 20, 1997) is a Scottish actor who played Bain in two installments of the Hobbit film series, Angus in Battleship, Helius in Wrath of the
Titans and as Toby Coleman in Tracy Beaker Returns.
</item 98>

<item 99>
She's a Rainbow
London Genre Psychedelic pop baroque pop psychedelic rock Length 2: 48 (US promo single edit) 4: 10 (US single) 4: 35 (album version) Label London (US) Decca
(UK) Songwriter (s) Jagger / Richards Producer (s) The Rolling Stones The Rolling Stones US singles chronology ``In Another Land ''(1967)`` She's a Rainbow''
(1967) ``Jumpin 'Jack Flash ''(1968) Their Satanic Majesties Request track listing 10 tracks Side one`` Sing This All Together'' ``Citadel ''`` In Another
Land'' ``2000 Man ''`` Sing This All Together (See What Happens)'' Side two ``She's a Rainbow ''`` The Lantern'' ``Gomper ''`` 2000 Light Years from Home'' ``On
with the Show ''
</item 99>

<item 100>
26th (Cameronian) Regiment of Foot
The 26th (Cameronian) Regiment of Foot was a Scottish infantry regiment of the British Army, active from 1689 to 1881. Although the regiment took the name of
its first colonel as The Earl of Angus's Regiment, it became popularly known as The Cameronians until 1751, when it was ranked as the 26th Foot. Under the
Childers Reforms it amalgamated with the 90th Regiment of Foot (Perthshire Volunteers) to form the Cameronians (Scottish Rifles) in 1881. The Cameronians were
themselves disbanded in 1968, meaning that no Army unit today perpetuates the lineage of the 26th Foot.
</item 100>
=== END ITEM id=4272c71b8a94de2f ===

=== ITEM id=f868b9186aee810c ===
Gold sentences and facts:
Sentence 0: During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions from him.
  Fact 0.0: During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407.
  Fact 0.1: Norbu writes that the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin Shekpa.
  Fact 0.2: The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa.
  Fact 0.3: The Yongle Emperor did not require the Karmapa to kowtow like a tributary vassal.
  Fact 0.4: According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left.
  Fact 0.5: According to Karma Thinley, the emperor gave the Karmapa a higher throne than his own.
  Fact 0.6: Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama.
  Fact 0.7: Rossabi and others write that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions from him.
Sentence 1: Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu, founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to early Tang.
  Fact 1.0: Archaeological discovery shows that "Nanjing Man" lived more than 500 thousand years ago.
  Fact 1.1: Zun, a kind of wine vessel, was found to exist in the Beiyinyangying culture of Nanjing about 5000 years ago.
  Fact 1.2: In the late Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state.
  Fact 1.3: According to some historians, Taibo's first stop was in the Nanjing area, based on discoveries in Taowu and Hushu culture.
  Fact 1.4: According to legend, Fuchai, King of the State of Wu, founded a fort named Yecheng in today's Nanjing area in 495 BC.
  Fact 1.5: In 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng on the outskirts of the present-day Zhonghua Gate.
  Fact 1.6: In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi in the western part of present-day Nanjing.
  Fact 1.7: Jinling Yi was renamed Moling during the reign of Qin Shi Huang.
  Fact 1.8: Since then, the city has experienced destruction and renewal many times.
  Fact 1.9: The area was successively part of Kuaiji, Zhang and Danyang prefectures in the Qin and Han dynasties.
  Fact 1.10: The area was part of the Yangzhou region, which was established as one of the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in the Han dynasty (106 BC).
  Fact 1.11: Nanjing was later the capital city of Danyang Prefecture.
  Fact 1.12: Nanjing had been the capital city of Yangzhou for about 400 years, from late Han to early Tang.
Sentence 2: The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the Karmapa:
  Fact 2.0: The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449).
  Fact 2.1: The edict was addressed to the Karmapa in 1445.
  Fact 2.2: The edict was written after the Karmapa's agent had brought holy relics to the Ming court.
  Fact 2.3: Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the Karmapa.

Retrieved items:
<item 1>
Nanjing
Nanjing, with a total land area of 6,598 square kilometres (2,548 sq mi), is situated in the heartland of drainage area of lower reaches of Yangtze River, and
in Yangtze River Delta, one of the largest economic zones of China. The Yangtze River flows past the west side and then north side of Nanjing City, while the
Ningzheng Ridge surrounds the north, east and south side of the city. The city is 300 kilometres (190 mi) west-northwest of Shanghai, 1,200 kilometres (750 mi)
south-southeast of Beijing, and 1,400 kilometres (870 mi) east-northeast of Chongqing. The downstream Yangtze River flows from Jiujiang, Jiangxi, through Anhui
and Jiangsu to East Sea, north to drainage basin of downstream Yangtze is Huai River basin and south to it is Zhe River basin, and they are connected by the
Grand Canal east to Nanjing.
</item 1>

<item 2>
Nanjing
Nanjing has a number of other names, and some historical names are now used as names of districts of the city, and among them there is the name Jiangning (江寧),
whose former character Jiang (江, River) is the former part of the name Jiangsu and latter character Ning (寧, simplified form 宁, Peace) is the short name of
Nanjing. When being the capital of a state, for instance, ROC, Jing (京) is adopted as the abbreviation of Nanjing. Although as a city located in southern part
of China becoming Chinese national capital as early as in Jin dynasty, the name Nanjing was designated to the city in Ming dynasty, about a thousand years
later. Nanjing is particularly known as Jinling (金陵, literally meaning Gold Mountain) and the old name has been used since the Warring States Period in Zhou
Dynasty.
</item 2>

<item 3>
Nanjing
Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in
Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in
Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to
early Tang.
</item 3>

<item 4>
Nanjing
Nanjing ( listen; Chinese: 南京, "Southern Capital") is the city situated in the heartland of lower Yangtze River region in China, which has long been a major
centre of culture, education, research, politics, economy, transport networks and tourism. It is the capital city of Jiangsu province of People's Republic of
China and the second largest city in East China, with a total population of 8,216,100, and legally the capital of Republic of China which lost the mainland
during the civil war. The city whose name means "Southern Capital" has a prominent place in Chinese history and culture, having served as the capitals of
various Chinese dynasties, kingdoms and republican governments dating from the 3rd century AD to 1949. Prior to the advent of pinyin romanization, Nanjing's
city name was spelled as Nanking or Nankin.
</item 4>

<item 5>
Sino-Tibetan relations during the Ming dynasty
During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that
the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin
Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma
Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement
made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions
from him.
</item 5>

<item 6>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 6>

<item 7>
Nanjing
Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying
culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is
in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu,
founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on
the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of
present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.
</item 7>

<item 8>
Nanjing
A monument to the huge human cost of some of the gigantic construction projects of the early Ming dynasty is the Yangshan Quarry (located some 15–20 km (9–12
mi) east of the walled city and Ming Xiaoling mausoleum), where a gigantic stele, cut on the orders of the Yongle Emperor, lies abandoned, just as it was left
600 years ago when it was understood it was impossible to move or complete it.
</item 8>

<item 9>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 9>

<item 10>
Sino-Tibetan relations during the Ming dynasty
In his usurpation of the throne from the Jianwen Emperor (r. 1398–1402), the Yongle Emperor was aided by the Buddhist monk Yao Guangxiao, and like his father,
the Hongwu Emperor, the Yongle Emperor was "well-disposed towards Buddhism", claims Rossabi. On March 10, 1403, the Yongle Emperor invited Deshin Shekpa, 5th
Karmapa Lama (1384–1415), to his court, even though the fourth Karmapa had rejected the invitation of the Hongwu Emperor. A Tibetan translation in the 16th
century preserves the letter of the Yongle Emperor, which the Association for Asian Studies notes is polite and complimentary towards the Karmapa. The letter of
invitation reads,
</item 10>
=== END ITEM id=f868b9186aee810c ===
