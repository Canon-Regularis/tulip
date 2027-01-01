# Glossary

Short definitions of the dialect terms used in tulip and its documentation. Most
link to the University of Warsaw's guide to Polish dialects, which is in Polish.

An arrow in an example goes from the standard Polish form to the dialect form.
Examples use ordinary Polish spelling, so they only approximate the sounds.

## Classification

### Dialect family

A large group of related local dialects, called a *dialekt* in Polish. In tulip
this is the `family` level: Greater Polish, Lesser Polish, Masovian, Silesian, and
Kashubian. These five are the
[traditional groups](https://gwarypolskie.uw.edu.pl/index8399.html?option=com_content&task=view&id=28&Itemid=82)
of Polish dialectology. The same guide now counts four, because Kashubian has the
legal status of a regional language. tulip adds a sixth value, Standard Polish, for
text that is not dialect at all.

### Regional dialect (gwara)

A *gwara* (plural *gwary*) is the traditional speech of a
[small area](https://gwarypolskie.uw.edu.pl/index7ef9.html?option=com_content&task=view&id=20&Itemid=82),
often only a few villages. A *dialekt* is a
[group of gwary](https://gwarypolskie.uw.edu.pl/index2389.html?option=com_content&task=view&id=255&Itemid=58)
spoken over a larger area. English uses "dialect" for both, and Polish writers often
swap the two words as well.

In tulip this is the `dialect` level: Podhale, Kurpie, Kujawy, and so on. Each of
these labels covers a whole region, so it is broader than a gwara in the strict
sense.

Podolia is a special case. That label comes from one village in Ukraine,
Maćkowce, whose Polish settlers came from an
[unknown part of Poland](https://mackowce.ijppan.pl/mackowce). Their speech has
features of several Polish dialects. Placing it under Lesser Polish is tulip's
simplification.

### Highlander dialects

The *gwary góralskie*, also called Goralic: the dialects of the Polish Carpathians,
such as those of Podhale, Orawa, Spisz, and the southern Żywiec area. They
[belong to Lesser Polish](https://gwarypolskie.uw.edu.pl/index9a45.html?option=com_content&task=view&id=503).
Podhale is the best known of them, but not the only one.

### Isogloss

A [line on a language map](https://gwarypolskie.uw.edu.pl/indexee5d.html?option=com_content&task=view&id=198&Itemid=58)
that shows how far one feature reaches. The line is a drawing aid. On the ground
the change is usually gradual.

tulip uses the word more loosely, for the sound feature itself. "This isogloss
fired" means that the text contains the feature, not that anything was placed on a
map.

### Ethnolect

A mostly neutral word for the speech of an ethnic or regional group. Writers use it
when they do not want to choose between "language" and "dialect", for example for
Kashubian or Silesian.

### Kashubian

The traditional speech of Kashubia, in northern Poland. Older works count it as a
dialect of Polish. Today it is more often treated as a separate language, and it is
the only regional language recognised in Polish law (article 19 of the act of
6 January 2005 on national and ethnic minorities and on the regional language).

tulip lists Kashubian as a dialect family because it follows the traditional
classification. That is a choice of labels, not a view on its status.

### Silesian

The traditional speech of Upper Silesia and Cieszyn Silesia. Whether it is a
language or a dialect of Polish is debated. tulip lists it as a family for the same
reason as Kashubian, and again takes no side.

## Sound changes

tulip ships four sound changes in
`src/tulip/features/text/lexicons/phonological_rules.yaml`. Each has a rule name,
which appears in feature names and explanations.

Only one of them, `soft_labials`, can be recognised directly. The other three
replace a sound with one that is common in standard Polish too, so finding the new
sound proves nothing. For those, tulip measures how often the standard spelling
still appears. If it is rare or missing, the change may be present.

The entries below describe the dialects first and then say what the rule covers. A
rule lists a whole region even if only part of it has the change.

### Mazurzenie

Rule name: `mazurzenie`.

The sounds *sz, ż, cz, dż* are said as *s, z, c, dz*: *jeszcze* → *jesce*,
*szyja* → *syja*, *żaba* → *zaba*. The sound written *rz* does not change, so
*rzeka* stays the same.

It is [found](https://gwarypolskie.uw.edu.pl/indexf8d5.html?option=com_content&task=view&id=176)
in most of the Masovian area, in most of Lesser Poland, and in northern Silesia.
That includes Kurpie, Masuria, Podhale, Spisz, and Orawa. Warmia and eastern
Podlasie do not have it.

**In tulip:** the rule lists all of Podlasie and Silesia, because tulip has no
separate label for western Podlasie or northern Silesia.

### Soft labials

Rule name: `soft_labials`. The full name is asynchronous soft labials.

In standard Polish the consonants in *pi, bi, wi, mi* are soft. In these dialects
the softness becomes a separate sound after the consonant: *piwo* → *psiwo*,
*biały* → *bziały*, *miasto* → *mniasto*.

It is often seen as typical of Kurpie, but it is
[just as common](https://gwarypolskie.uw.edu.pl/indexdadd.html?option=com_content&task=view&id=506)
in farther Mazovia (*Mazowsze dalsze*). It can also be heard in Warmia, Masuria,
and nearby areas.

**In tulip:** the new spellings are easy to spot, so this rule finds the change
directly. A list of standard words such as *mnie* and *ziemniak* prevents false
matches. The rule lists Kurpie, Mazovia, Warmia, and Masuria.

### Final -ch as -k

Rule name: `final_ch_to_k`.

A *-ch* at the end of a word is said as *-k*: *na nogach* → *na nogak*,
*dach* → *dak*. This is a
[Lesser Polish change](https://gwarypolskie.uw.edu.pl/index96f6.html?option=com_content&task=view&id=138&Itemid=58).
In [Podhale](https://gwarypolskie.uw.edu.pl/indexaed6.html?option=com_content&task=view&id=442&Itemid=18)
it affects every final *-ch*. Over a wider area it affects mainly grammatical
endings. Spisz mostly has
[*-f* instead](https://gwarypolskie.uw.edu.pl/indexea9d.html?option=com_content&task=view&id=401).

Silesian traditionally keeps *-ch*. It has
[*na nogach* and *byłech*](https://gwarypolskie.uw.edu.pl/index23ce.html?option=com_content&task=view&id=854&Itemid=19)
("I was") where Lesser Polish has *na nogak* and *byłek*. Some *-k* forms do occur
in the [strip of Silesia next to Lesser Poland](https://gwarypolskie.uw.edu.pl/indexbe1e.html?option=com_content&task=view&id=989&Itemid=19).

The *-ch* in *byłech* is a
[remnant of an old past tense](https://gwarypolskie.uw.edu.pl/index94f8.html?option=com_content&task=view&id=283&Itemid=58),
the aorist.

**In tulip:** the rule changes every final *-ch*, as in Podhale. It lists Podhale,
Orawa, and Lesser Poland, but not Spisz.

### Kaszubienie

Rule name: `kaszubienie`.

The soft sounds *ś, ź, ć, dź* are
[said as](https://gwarypolskie.uw.edu.pl/indexf8d5.html?option=com_content&task=view&id=176)
*s, z, c, dz*: *ściana* → *scana*, *siedzieć* → *sedzec*. It is the
[defining feature](https://web.archive.org/web/2020id_/http://www.dialektologia.uw.edu.pl/index.php?l1=leksykon-kaszubski&lid=1150)
of Kashubian. It mirrors mazurzenie: a different set of sounds merges into the same
*s, z, c, dz*.

Before a vowel Polish spells these sounds *si, zi, ci, dzi*, as in *ziemia* →
*zemia*.

**In tulip:** the rule covers both spellings. It leaves out words such as *zima*,
where the *i* is also the vowel and cannot simply be dropped.

## Podhale markers

tulip also ships lists of words that point to a dialect, in
`src/tulip/features/text/lexicons/dialect_markers.yaml`. These are the ones for
Podhale.

| Word | Meaning | Also used elsewhere |
| --- | --- | --- |
| *kaj* | where | Yes, in Silesia and many other dialects |
| *ka* | where (short form) | Not known |
| *hej* | a call or particle, common in songs; "yes" in a few places | Yes, everyday Polish for "hey" |
| *baca* | senior shepherd in charge of a mountain pasture | Yes, known in general Polish |
| *juhas* | younger shepherd who works for the *baca* | Yes, known in general Polish |
| *holny* | the *halny*, a warm, gusty mountain wind | The standard form is *halny* |
| *ciupaga* | highlander's stick with a small axe head | Yes, known in general Polish |
| *gazda* | farmer who owns the farm | Yes, across the south, and known in general Polish |
| *watra* | campfire | Yes, in other mountain areas |
| *dutki* | money | Yes, in nearby areas; also spelled *dudki* |

Few of these words belong to Podhale alone. A match suggests a text from the
southern highlands, or about them, and not Podhale for certain.
